"""Sensorless grip-load coupling (GLC): a 200 Hz grip-force controller that holds an object the way a human hand does,
from motor current only (the svc channel: grip force Ĝ, payload m̂, their σ).

The human motor-control picture (Johansson & Westling 1984, 1987; Flanagan & Wing 1997; Johansson & Flanagan 2009):
  1. Grip force (GF) is coupled to load force (LF): GF tracks LF in parallel, with a safety margin above the slip
     limit LF / (2 μ) -- during the lift and *during arm motion*, where GF rises with the inertial load in phase, i.e.
     from an internal model of the planned movement (anticipatory, feedforward), not by waiting for slips.
  2. The margin adapts to friction: on slippery surfaces GF/LF is higher; after a slip the ratio is raised and kept.
  3. A slip triggers a fast catch-up response (~70 ms): GF steps up.
  4. Too high a GF is avoided (fragile objects; fatigue): the hand uses the smallest GF that holds safely.

Our version, per proprio step:
  * load force from the svc payload estimate and the *planned* hand acceleration a_plan(t) (the arm's own plan is
    the internal model): LF = m̂ ‖g ẑ + a_plan‖ (the parallel jaws hold every tangential load by friction);
    before lift-off m̂ is a prior (the task's heaviest class), after it the svc estimate.
  * risk-optimal target (a chance-constrained / Bayes-risk grip law): the true per-jaw force needed is
    F_req = LF / (2 μ); with the estimate uncertain (σ_m, σ_G) and μ known only to lie in [μ_lo, μ_hi], choose the
    commanded grip T that minimises   c_slip · P(G < F_req) + c_crush · P(G > F_cap)   with G ~ N(T, σ_G²),
    F_req ~ N(LF̂ / (2 μ̂), σ_L² / (2 μ̂)²), F_cap the object's fragility bound (≥ 1.5 x its gentle reference grip,
    svc/rl/grip_ref.py). Closed form through the normal CDF, minimised on a grid of T.
  * friction adaptation: μ̂ starts at μ_lo (slippery, conservative). Every held step without slip proves
    μ ≥ LF / (2 G); after the lift the controller *relaxes* the grip slowly (human grip relaxation) while no slip is
    seen, which raises that lower bound, until the target sits at the risk-optimal point for the learnt μ̂.
  * slip reflex: a slip shows in the current as the arm suddenly carrying less of the payload (fast payload reading
    below the held estimate) -> T jumps by `reflex_gain`, μ̂ is lowered, relaxation stops for the rest of the hold.
  * force loop: jaw target = measured jaw position - T / k_p (servo stiffness) + an integral correction on the
    current-based grip estimate Ĝ (the servo's own position loop is the inner loop).

What this gives that a learned current feature cannot: an estimate in newtons and kilograms with a σ can sit inside
a feedback loop and a constraint (P(crush) ≤ ε); a feature inside a policy cannot.

Used by svc/rl/eval_glc.py (scripted episodes) and, through `make()`, as a drop-in for the RL envs (the policy's grip
action is ignored while the controller holds the object; the plan or the policy decides when to open).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.stats import norm

from svc.rl.svc_channel import G
from svc.sim.pick_place import PHASES

HOLD_PHASES = ("close", "settle", "lift", "carry", "weigh", "lower")


@dataclass
class GLCConfig:
    source: str = "svc"           # estimates from "svc" (motor current) or "oracle" (true grip, mass, friction)
    mu_lo: float = 0.5            # friction known only to lie in [mu_lo, mu_hi] (the env's randomisation range)
    mu_hi: float = 1.0
    m_prior: float = 0.35         # [kg] unused by the load-phase law (kept for the "prior" ablation)
    load_phase: bool = True       # before lift-off: grip coupled to the *measured* load force (human loading phase);
                                  # False: to the prior m_prior (the heaviest expected object)
    preload: float = 0.6          # [N] grip at contact, before the load phase (human: a small preload first)
    sigma_load: float = 0.05      # [kg] σ of the load-phase payload reading (the fast, unfiltered observer)
    cap_floor: float = 1.5        # [N] fragility bound for objects without a reference (the env's least threshold)
    sigma_m_floor: float = 0.03   # [kg] lower bound on the payload estimate's σ
    sigma_G: float = 0.4          # [N] σ of the current-based grip estimate (measured by eval_glc --calib)
    c_slip: float = 1.0           # relative cost of a slip (drop) and of a crush
    c_crush: float = 1.0
    cap_ref: float = 1.5          # fragility bound F_cap = cap_ref x the object's gentle reference grip
    feedforward: bool = True      # anticipatory coupling to the planned acceleration
    risk: bool = True             # risk-optimal target (False: fixed margin x F_req, no σ)
    margin: float = 1.3           # fixed safety margin when risk=False (human GF/LF safety margin ~ 10-40 %)
    relax: bool = True            # friction learning by grip relaxation after the lift
    relax_rate: float = 0.25      # [1/s] relaxation of μ̂'s lower bound toward μ_hi (fractional per second)
    reflex: bool = True           # slip reflex
    reflex_mu: float = 0.75       # on a slip μ̂ x this (the GF/LF ratio is raised and kept: human after-slip change)
    slip_drop: float = 0.45       # slip: smoothed fast payload reading below (1 - this) x the held estimate ...
    slip_time: float = 0.05       # ... for this long [s]
    slip_tau: float = 0.02        # [s] smoothing of the fast payload reading
    refractory: float = 0.5       # [s] after a reflex
    v_close: float = 0.08         # [m/s] jaw closing speed before contact
    contact_gap: float = 0.002    # [m] contact: jaw lags its closing command by this much (stall) or Ĝ > 0.4 N
    ki: float = 25.0              # [1/s] integral gain of the force loop on Ĝ
    t_min: float = 0.3            # [N] least commanded grip while holding
    # --- multi-finger hand (LEAP): the controlled variable is the closing synergy s, the force the fingers' sum
    cap_ref_hand: float = 2.0     # hand fragility bound: >= 2 x the gentle reference (break_factor_hand)
    sigma_G_hand: float = 5.0     # [N] σ of the current-based summed finger force (svc_channel report: 4-7 N held)
    ratio_sigma: float = 0.25     # relative σ of the needed grip/load ratio (a power grasp has no closed-form μ law)
    preload_hand: float = 0.3     # x reference: grip at contact before the load phase
    contact_hand: float = 3.0     # [N] summed finger force that counts as contact
    v_s: float = 0.6              # [1/s] synergy closing speed before contact
    ks: float = 2.0               # [1/s] synergy integral gain per reference-normalised force error
    reflex_ratio: float = 1.25    # hand: on a slip the grip/load ratio x this (kept for the hold)
    eps_slip: float = 0.05        # minimum-effort chance constraint: the least grip with P(slip) <= this (humans also
                                  # minimise grip effort; a pure slip-vs-crush risk drives the grip up to the cap)
    sigma_G_rel: float = 0.3      # hand: the force estimate's σ grows with the force (it reads low near saturation)


class GLCMixin:
    """Mixed in front of a task env (obs "svc" or "oracle"); overrides _ctrl and _physics (jaw command at 200 Hz)."""

    glc: GLCConfig = GLCConfig()

    def _glc_reset(self) -> None:
        self.glc_engaged, self.glc_contact = False, False
        self.glc_q, self.glc_I, self.glc_T = None, 0.0, 0.0
        self.glc_mu = self.glc.mu_lo
        self.glc_slips, self.glc_slip_t, self.glc_refr, self.glc_mfast = 0, 0.0, 0.0, 0.0
        self.glc_s, self.glc_rscale = None, 1.0
        self.glc_relax_ok = True
        self.glc_lifted_t = None
        self.glc_phase = None          # set by a scripted driver; else from the residual plan's progress
        self.glc_log = []

    def reset(self, *, seed=None, options=None):
        self._glc_reset()
        return super().reset(seed=seed, options=options)

    # ------------------------------------------------------------------ helpers
    def _phase(self) -> str:
        if self.glc_phase is not None:
            return self.glc_phase
        if getattr(self, "plan_phase", None) is not None:
            return PHASES[int(self.plan_phase[int(min(self.plan_k, len(self.plan_phase) - 1))])]
        return "free"

    def _a_plan(self) -> np.ndarray:
        """Planned hand acceleration at the current plan step (finite differences of the plan's grasp point)."""
        if not self.glc.feedforward or getattr(self, "plan_q", None) is None:
            return np.zeros(3)
        k = int(getattr(self, "glc_k", self.plan_k))
        if not 1 <= k < len(self.plan_q) - 1:
            return np.zeros(3)
        if getattr(self, "_plan_ee", None) is None or len(self._plan_ee) != len(self.plan_q):
            self._plan_ee = np.array([self._ee(q) for q in self.plan_q])
        dt = 1.0 / self.cfg.ctrl_hz
        a = (self._plan_ee[k + 1] - 2 * self._plan_ee[k] + self._plan_ee[k - 1]) / dt ** 2
        return np.clip(a, -20, 20)

    def _cap(self) -> float:
        ref = self.grip_ref.get(self.objects[self.k_obj], {}).get("gentle", 0.0)
        return self.glc.cap_ref * ref if ref > 0.5 else self.glc.cap_floor

    def _estimates(self):
        """(grip per jaw Ĝ, payload m̂, σ_m, lifted?, fast payload reading) from the configured source."""
        c = self.glc
        ng = slice(6, 10) if self.hand else slice(6, 7)
        if c.source == "oracle":
            lifted = self.lifted
            load = max(0.0, -float(self.f_true[2])) / G       # true weight the hand carries now
            return float(self.f_true[ng].sum()), float(self.mass), 0.0, lifted, load
        sp = self.svcp
        g_hat = float(self.f_svc_raw[ng].sum())
        lifted = sp.m_n > 0
        m_fast = max(0.0, -float(self.glc_Wz_fast) / G)
        return g_hat, float(sp.m_hat) if lifted else 0.0, c.sigma_m_floor, lifted, m_fast

    def _target(self, m_hat: float, sig_m: float, lifted: bool, m_load: float) -> float:
        """Risk-optimal commanded grip: argmin_T c_slip P(G < F_req) + c_crush P(G > F_cap), G ~ N(T, σ_G²)."""
        c = self.glc
        if lifted:
            m, s_m = m_hat, sig_m
        elif c.load_phase:                                   # loading phase: grip follows the load the arm takes up
            m, s_m = m_load, c.sigma_load
        else:
            m, s_m = c.m_prior, 0.0
        acc = np.array([0.0, 0.0, G]) + self._a_plan()
        L, sL = m * np.linalg.norm(acc), s_m * np.linalg.norm(acc)
        mu = self.glc_mu if c.source != "oracle" else self.mu
        req = L / (2 * mu)
        cap = self._cap()
        if not c.risk or c.source == "oracle":
            T = c.margin * req
        else:
            sG, sR = c.sigma_G, sL / (2 * mu)
            Ts = np.linspace(c.t_min, max(c.t_min + 0.1, min(3 * req + 3 * sG, 30.0)), 300)
            p_slip = norm.cdf((req - Ts) / np.sqrt(sG ** 2 + sR ** 2 + 1e-9))
            p_crush = norm.sf((cap - Ts) / sG)
            T = float(Ts[np.argmin(c.c_slip * p_slip + c.c_crush * p_crush)])
        return max(c.t_min, c.preload if not lifted else 0.0, T)

    def _glc_apply(self) -> None:
        """Write the jaw command (called before every proprio step's physics, so it holds over the whole period)."""
        if not self.glc_engaged:
            return
        if self.hand:
            if self.glc_s is None:
                return
            q = self.grip_open + self.glc_s * (self.grip_closed - self.grip_open)
            for qi, col in zip(q, self.grip_cols):
                a = np.flatnonzero(self.act_j == col)
                if len(a):
                    self.data.ctrl[self.act_ids[a[0]]] = qi + self.dyn.bias[col] / self.kp[a[0]]
            return
        if self.glc_q is None:
            return
        col = int(self.grip_cols[0])
        a = np.flatnonzero(self.act_j == col)
        if len(a):
            self.data.ctrl[self.act_ids[a[0]]] = self.glc_q

    # ------------------------------------------------------------------ hand
    def _ref(self) -> float:
        return float(self.grip_ref.get(self.objects[self.k_obj], {}).get("gentle", 0.0))

    def _target_hand(self, m_hat, sig_m, lifted, m_load) -> float:
        """The object's gentle reference grip (a familiar-object prior: the grip that holds it at its nominal mass)
        scaled by the measured load relative to that nominal mass -- grip-load coupling around a learnt operating
        point -- through the same risk law. Loading phase: the preload only (the fast reading is too noisy for a
        x46 ratio; the hand's reference grips are 5-18x the friction minimum, grip_ref.py)."""
        from svc.sim.pick_place import OBJECTS
        c, ref = self.glc, self._ref()
        m_nom = OBJECTS[self.objects[self.k_obj]].mass
        if not lifted:
            return c.preload_hand * ref * self.glc_rscale
        acc = np.linalg.norm(np.array([0.0, 0.0, G]) + self._a_plan()) / G
        req = ref * float(np.clip(m_hat / m_nom, 0.5, 3.0)) * acc * self.glc_rscale
        cap = c.cap_ref_hand * ref
        if not c.risk or c.source == "oracle":
            return c.margin * req
        sR = np.hypot(c.ratio_sigma * req, ref / m_nom * sig_m * acc)
        z = norm.isf(c.eps_slip)
        sG = lambda T: np.hypot(c.sigma_G_hand, c.sigma_G_rel * T)
        T = req + z * np.hypot(sR, sG(req))                      # least grip with P(slip) <= eps
        T_cap = cap - z * sG(cap) / (1 + z * c.sigma_G_rel)       # largest grip with P(crush) <= eps (approx.)
        return float(min(T, max(T_cap, c.preload_hand * ref)))

    def _glc_step_hand(self, ph: str) -> None:
        c = self.glc
        if ph not in HOLD_PHASES:
            self.glc_engaged = False
            return
        if not self.glc_engaged:
            self.glc_engaged = True
            dg = self.grip_closed - self.grip_open
            q = self.meas[0][self.grip_cols]
            self.glc_s = float(np.clip((q - self.grip_open) @ dg / (dg @ dg), 0, 1))
        g_hat, m_hat, sig_m, lifted, m_fast = self._estimates()
        ref = max(self._ref(), 10.0)
        if not self.glc_contact:
            self.glc_s = min(1.0, self.glc_s + c.v_s * self.dt)
            if g_hat > c.contact_hand:
                self.glc_contact = True
        if self.glc_contact:
            self.glc_mfast += self.dt / c.slip_tau * (m_fast - self.glc_mfast)
            if lifted:
                self.glc_lifted_t = (self.glc_lifted_t or 0.0) + self.dt
                self.glc_refr = max(0.0, self.glc_refr - self.dt)
                if (c.reflex and self.glc_refr == 0.0 and m_hat > 0.02 and self.glc_lifted_t > 0.3
                        and self.glc_mfast < (1 - c.slip_drop) * m_hat):
                    self.glc_slip_t += self.dt
                    if self.glc_slip_t >= c.slip_time:
                        self.glc_rscale *= c.reflex_ratio
                        self.glc_slip_t, self.glc_refr = 0.0, c.refractory
                        self.glc_slips += 1
                else:
                    self.glc_slip_t = 0.0
            T = self._target_hand(m_hat, sig_m, lifted, max(0.0, self.glc_mfast))
            self.glc_T = T
            self.glc_s = float(np.clip(self.glc_s + c.ks * self.dt * (T - g_hat) / ref, 0.0, 1.0))
        self._glc_apply()
        self.glc_log.append((ph, g_hat, float(self.f_true[6:10].sum()), self.glc_T, m_hat, self.glc_rscale,
                             self.glc_slips))

    # ------------------------------------------------------------------ per proprio step
    def _glc_step(self) -> None:
        c = self.glc
        ph = self._phase()
        if self.hand:
            return self._glc_step_hand(ph)
        col = int(self.grip_cols[0])
        q_meas = float(self.meas[0][col])
        if ph not in HOLD_PHASES:
            if self.glc_engaged:                             # released: back to the plan / policy
                self.glc_engaged = False
            return
        if not self.glc_engaged:
            self.glc_engaged, self.glc_q = True, q_meas
        g_hat, m_hat, sig_m, lifted, m_fast = self._estimates()
        if not self.glc_contact:                             # close at a moderate speed until the jaws stall / feel it
            self.glc_q = max(float(self.grip_closed[0]), self.glc_q - c.v_close * self.dt)
            if q_meas - self.glc_q > c.contact_gap or g_hat > 0.4:
                self.glc_contact = True
                self.glc_I = 0.0
        if self.glc_contact:
            self.glc_mfast += self.dt / c.slip_tau * (m_fast - self.glc_mfast)
            if lifted and self.glc_lifted_t is None:
                self.glc_lifted_t = 0.0
            if self.glc_lifted_t is not None:
                self.glc_lifted_t += self.dt
                self.glc_refr = max(0.0, self.glc_refr - self.dt)
                # slip reflex: the arm suddenly carries much less than the held payload
                if (c.reflex and self.glc_refr == 0.0 and m_hat > 0.02 and self.glc_lifted_t > 0.3
                        and self.glc_mfast < (1 - c.slip_drop) * m_hat):
                    self.glc_slip_t += self.dt
                    if self.glc_slip_t >= c.slip_time:
                        self.glc_mu = max(c.reflex_mu * self.glc_mu, 0.3)
                        self.glc_relax_ok, self.glc_slip_t = False, 0.0
                        self.glc_refr = c.refractory
                        self.glc_slips += 1
                else:
                    self.glc_slip_t = 0.0
                # friction learning by relaxation: no slip so far -> μ is at least this much
                if c.relax and self.glc_relax_ok and c.source != "oracle" and self.glc_lifted_t > 0.3:
                    self.glc_mu = min(c.mu_hi, self.glc_mu * (1 + c.relax_rate * self.dt))
            T = self._target(m_hat, sig_m, lifted, max(0.0, self.glc_mfast))
            self.glc_T = T
            kp = float(self.kp[self.act_j == col][0]) if np.any(self.act_j == col) else float(self.kp[-1])
            self.glc_I += c.ki * self.dt * (T - g_hat) / kp      # integral correction on the current-based Ĝ
            self.glc_I = float(np.clip(self.glc_I, -0.02, 0.02))
            self.glc_q = float(np.clip(q_meas - T / kp - self.glc_I, self.grip_closed[0], self.grip_open[0]))
        self._glc_apply()
        self.glc_log.append((ph, g_hat, float(self.f_true[6]), self.glc_T, m_hat, self.glc_mu, self.glc_slips))

    # ------------------------------------------------------------------ the control period (mirrors GraspEnv._physics)
    def _physics(self) -> None:
        m, d = self.model, self.data
        for _ in range(self.n_prop):
            self._glc_apply()
            for _ in range(self.n_sub):
                mujoco.mj_step(m, d)
            q, qd, i, _ = self.sensors.read(m, d)
            self.meas = (q, qd, i)
            self.glc_Wz_fast = 0.0
            if self.cfg.obs in ("svc", "svc_basic"):
                taring = self.t < 10 or self.taring
                sp = self.svcp
                free = taring or (sp is not None and not sp.gripped_ever and sp.p_contact < 0.2)
                r = self.est.residual(q, qd, i, free=free).copy()
                if sp is not None:
                    if free:
                        sp.fit_bias(q, r[self.arm])
                    r[self.arm] -= sp.bias(q)
                f = self._svc_forces(q, r)
                if taring:
                    self.tare = (self.tare * self.tare_n + f[:6]) / (self.tare_n + 1)
                    self.tare_n += 1
                f[:6] -= self.tare
                if sp is not None:
                    r_fast = self.est.observer.r[self.arm] - sp.bias(q)
                    W_fast = self.Jw @ r_fast - self.tare
                    self.glc_Wz_fast = float(W_fast[2])
                    sp.update(f[:6], W_fast, f[6:], self.dyn.data.site_xpos[self.dyn_site][2],
                              r[self.arm], self.est.sigma[self.arm], self.Jw, free)
                self.f_svc_raw = f
            if self.glc.source == "oracle":                  # the true grip (per control period is too slow)
                from svc.sim.ground_truth import robot_contacts
                self.f_true = self._true_forces(robot_contacts(m, d, self.idx), self._obj_forces())
            self._glc_step()
        if self.svcp is not None:
            self.f_svc = self.svcp.out(self.f_svc_raw)
        elif self.cfg.obs == "svc_basic":
            self.f_svc = self.f_svc_raw
        self.t += 1


def make(Env, Cfg, robot: str, seed: int, obs: str = "svc", reward: str = "shaped", glc: GLCConfig | None = None,
         **kw):
    cls = type(f"{Env.__name__}_glc", (GLCMixin, Env), {"glc": glc or GLCConfig()})
    return cls(Cfg(robot=robot, obs=obs, reward=reward, **kw), seed=seed)
