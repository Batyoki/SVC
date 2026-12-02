"""Lock-in servo-current sensing ("probe and demodulate"): a small known vertical dither of the hand, and the payload's
mass read from the part of the software wrench that moves *at the dither frequency, in phase with the acceleration*.

Why. Passive current sensing -- ours (svc/rl/svc_channel.py: m̂ = -F_z / g during the carry) and Current as Touch's
learned map from raw current alike -- reads the load at DC, where every error of a servo lives: the nominal arm's
gravity-model error (pose dependent; the RLS fit only sees pre-grasp poses), gear friction and its stiction band,
Hall-sensor offset drift, load-dependent friction. Light objects drown in it (svc read 0.08 kg as 0.22 kg; tray
accuracy 0.79 on the narrow-gap masses, svc/rl/eval_ood_mass.py).

How. A payload m held in the hand pushes on it with W_z = -m (g + z̈). Add z(t) = A sin(ωt) to the hand's target:
z̈ = -ω² z, so the payload's *inertia* puts a component W_ω = m ω² Z at ω, exactly in phase with the position. A
synchronous (lock-in) demodulator against the known reference e^{-jωt} keeps only that narrow band:

    m̂_in = Re{ W_ω / (H(ω) ω² Z_ω) } - m̂_0

  * DC errors (gravity model, offset, drift, load friction at rest) are outside the band: rejected.
  * Coulomb / viscous friction at ω is in phase with the *velocity*, 90° away: it lands in the imaginary part.
  * H(ω) is the momentum observer's known transfer function (first order, gain K), so the filter's lag is undone.
  * m̂_0: the same quantity on the empty hand before the grasp (the arm model's own inertia error), subtracted.
  * Noise: the same demodulation at an unexcited side frequency ω' measures the in-band noise floor, so every
    estimate carries a σ (no tuning against ground truth).

Equivalence-principle fusion. The passive channel measures gravitational mass (precise, biased); the lock-in channel
inertial mass (unbiased, noisier). They must agree; inverse-variance fusion with the passive channel's bias prior
gives m̂ and its σ, and the difference is a live, in-contact estimate of the passive channel's bias.

The output goes into the existing m̂ slot of the svc observation (same units, kg), so a policy trained on the plain
svc channel can use it unchanged: the interface is physical, so a better sensor is a drop-in. A learned current
feature (obs=cat) cannot be upgraded this way.

Used by svc/rl/eval_lockin.py (estimator accuracy and drop-in policy evaluation). Off unless wrapped by make().
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from svc.rl.svc_channel import G


@dataclass
class LockinConfig:
    freqs: tuple = (4.0, 8.0)  # [Hz] dither tones (inside the PD servo's bandwidth, above the carry's own motion). Two
                               # tones separate inertia (∝ ω²) from position-phase errors that do not scale with ω²
                               # (gravity-model error, grasp compliance): Re(W/Z) = m ω² + k at each tone.
    amps: tuple = (0.008, 0.016)  # [m] commanded vertical amplitude per tone. The ViperX position servos roll off:
                               # 15 mm at 6 Hz gives ~1.6 mm of motion (~2.3 m/s²), 20 mm at 8 Hz 1.8 mm (measured)
    side: float = 1.37         # side frequency ratio (of the first tone) for the noise floor (unexcited)
    dither: bool = True        # inject the dither (False: demodulate only -- no signal, shows the floor)
    use: str = "fused"         # what goes into the m̂ slot: "grav" (plain svc), "inertial", "fused"
    fit_k: bool = True         # two or more tones: fit m and k (else m from each tone alone, averaged)
    sigma_grav: float = 0.06   # [kg] prior 1-σ bias of the passive (gravitational) payload estimate
    min_zamp: float = 2e-4     # [m] measured motion amplitude (per tone) below which no estimate is made
    min_cycles: float = 3.0    # lock-in estimate valid after this many periods of the lowest tone of lifted hold
    hp_tau: float = 0.08       # [s] the same high-pass on wrench and position before demodulation (removes the
                               # carry's own slow motion; a common linear filter leaves their ratio at ω unchanged)
    release_s: float = 0.25    # [s] a hold ends only after this long without grip (the grip reading flickers)
    log: bool = False          # keep the raw per-proprio-step signals in self.lk_log (analysis)


class LockinMixin:
    """Mixed in front of a task env whose obs set is "svc"; overrides _ctrl (dither) and _physics (demodulation)."""

    lk: LockinConfig = LockinConfig()

    # ------------------------------------------------------------------ dither
    def _ctrl(self, q_des: np.ndarray) -> None:
        super()._ctrl(q_des)                                # nominal targets + gravity feed-forward (dyn at q_des)
        self.lk_ctrl0 = self.data.ctrl[self.act_ids].copy()
        m, d = self.dyn.model, self.dyn.data
        jp = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, None, self.dyn_site)
        jz = jp[2, self.dyn.idx.dofs[self.arm]]
        dq = np.zeros(self.idx.n)
        dq[self.arm] = jz / max(jz @ jz, 1e-6)              # min-norm joint motion for a unit vertical hand motion
        self.lk_dir = dq

    def _dither(self, t: float) -> float:
        return float(sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(self.lk.freqs, self.lk.amps)))

    def _lk_reset(self) -> None:
        nt = len(self.lk.freqs)
        self.lk_time = 0.0
        self.lk_acc = dict(F=np.zeros(nt, complex), Z=np.zeros(nt, complex), Fs=0j, n=0)
        self.lk_tare = dict(F=np.zeros(nt, complex), Z=np.zeros(nt, complex), n=0)   # empty hand, carry pose
        self.lk_R0 = np.zeros(nt)
        self.lk_on_prev = False
        self.lk_lp, self.lk_off = None, 0.0
        self.lk_m_in, self.lk_sig_in, self.lk_k = None, None, None
        self.lk_m, self.lk_sig = None, None
        self.lk_zamp = np.zeros(nt)
        self.lk_log = []

    def reset(self, *, seed=None, options=None):
        self._lk_reset()
        self.lk_dir = None
        return super().reset(seed=seed, options=options)

    def _H(self, w) -> np.ndarray:
        K = float(np.mean(self.est.observer.K[self.arm]))
        return K / (K + 1j * np.asarray(w))                 # r = K/(s+K) τ_ext (MomentumObserver, unfiltered state)

    # ------------------------------------------------------------------ demodulation (per proprio step)
    def _lk_update(self, Wz_fast: float, z: float, sp) -> None:
        lk, t = self.lk, self.lk_time
        w = 2 * np.pi * np.asarray(lk.freqs)
        ws = w[0] * lk.side
        e, es = np.exp(-1j * w * t), np.exp(-1j * ws * t)
        b = self.dt / lk.hp_tau                              # matched high-pass: x - (slow average of x)
        if self.lk_lp is None:
            self.lk_lp = np.array([Wz_fast, z])
        self.lk_lp += b * (np.array([Wz_fast, z]) - self.lk_lp)
        z_raw = z
        Wz, zh = Wz_fast - self.lk_lp[0], z - self.lk_lp[1]
        held = sp.gripped_ever and float(self.f_svc_raw[6:].sum() if self.hand else self.f_svc_raw[6]) > \
            sp.cfg.grip_hold
        self.lk_off = 0.0 if held else self.lk_off + self.dt
        lifted_now = held and sp.z_grip is not None and z_raw > sp.z_grip + sp.cfg.lift_dz
        lifted = lifted_now or (self.lk_on_prev and self.lk_off < lk.release_s)
        if lk.log:
            self.lk_log.append((t, Wz_fast, z_raw, float(lifted), float(held), float(sp.gripped_ever)))
        if self.taring and not sp.gripped_ever:             # in-band tare: the empty hand's own response (arm-model
            T = self.lk_tare                                # inertia x k_t error, gravity-model stiffness) per tone
            T["n"] += 1
            T["F"] += (2 * Wz * e - T["F"]) / T["n"]
            T["Z"] += (2 * zh * e - T["Z"]) / T["n"]
            if T["n"] * self.dt >= 1.0 / min(lk.freqs) and np.abs(T["Z"]).min() > lk.min_zamp:
                self.lk_R0 = np.real(T["F"] / (self._H(w) * T["Z"]))
        if lifted and not self.lk_on_prev:                  # a new lifted hold: start averaging afresh
            self.lk_acc = dict(F=np.zeros(len(w), complex), Z=np.zeros(len(w), complex), Fs=0j, n=0)
        self.lk_on_prev = lifted
        if not lifted:
            return
        A = self.lk_acc
        A["n"] += 1
        a = 1.0 / A["n"]                                    # running mean over the hold (one object, one mass)
        A["F"] += a * (2 * Wz * e - A["F"])
        A["Z"] += a * (2 * zh * e - A["Z"])
        A["Fs"] += a * (2 * Wz * es - A["Fs"])
        self.lk_zamp = np.abs(A["Z"])
        if A["n"] * self.dt < lk.min_cycles / min(lk.freqs) or self.lk_zamp.min() < lk.min_zamp:
            return
        R = np.real(A["F"] / (self._H(w) * A["Z"])) - self.lk_R0   # per tone, minus the tare: m ω² + k
        if lk.fit_k and len(w) > 1:
            X = np.stack([w ** 2, np.ones_like(w)], 1)
            m, k = np.linalg.lstsq(X, R, rcond=None)[0]
        else:
            m, k = float(np.mean(R / w ** 2)), 0.0
        # noise floor: side-band wrench at the first tone's averaging, through the same fit's gain for m
        gain = (1.0 / (w[-1] ** 2 - w[0] ** 2)) * np.sqrt(np.sum(1 / np.abs(A["Z"]) ** 2)) if (lk.fit_k and len(w) > 1) \
            else float(np.sqrt(np.mean(1 / (np.abs(A["Z"]) * w ** 2) ** 2)))
        self.lk_m_in, self.lk_k = max(0.0, float(m)), float(k)
        self.lk_sig_in = float(abs(A["Fs"]) * gain) + 1e-3

    def _lk_output(self) -> None:
        """Replace m̂ (and the payload compensation of F_z) in f_svc with the configured estimate."""
        sp, lk = self.svcp, self.lk
        if sp is None or self.lk_m_in is None or lk.use == "grav":
            return
        ng = 4 if self.hand else 1
        m_g = sp.m_hat if sp.m_n > 0 else None
        if lk.use == "inertial" or m_g is None:
            m, s = self.lk_m_in, self.lk_sig_in
        else:
            wg, wi = 1 / lk.sigma_grav ** 2, 1 / self.lk_sig_in ** 2
            m, s = (wg * m_g + wi * self.lk_m_in) / (wg + wi), (wg + wi) ** -0.5
        self.lk_m, self.lk_sig = m, s
        if sp.m_n > 0:
            self.f_svc[2] += (m - sp.m_hat) * G
        self.f_svc[6 + ng] = m

    # ------------------------------------------------------------------ the control period (mirrors GraspEnv._physics)
    def _physics(self) -> None:
        m, d, lk = self.model, self.data, self.lk
        for _ in range(self.n_prop):
            if lk.dither and self.lk_dir is not None and self.t >= 10:
                d.ctrl[self.act_ids] = self.lk_ctrl0 + self._dither(self.lk_time) * self.lk_dir[self.act_j]
            for _ in range(self.n_sub):
                mujoco.mj_step(m, d)
            self.lk_time += self.dt
            q, qd, i, _ = self.sensors.read(m, d)
            self.meas = (q, qd, i)
            taring = self.t < 10 or self.taring
            sp = self.svcp
            free = taring or (not sp.gripped_ever and sp.p_contact < 0.2)
            r = self.est.residual(q, qd, i, free=free).copy()
            if free:
                sp.fit_bias(q, r[self.arm])
            r[self.arm] -= sp.bias(q)
            f = self._svc_forces(q, r)
            if taring:
                self.tare = (self.tare * self.tare_n + f[:6]) / (self.tare_n + 1)
                self.tare_n += 1
            f[:6] -= self.tare
            r_fast = self.est.observer.r[self.arm] - sp.bias(q)
            W_fast = self.Jw @ r_fast - self.tare
            z = float(self.dyn.data.site_xpos[self.dyn_site][2])
            sp.update(f[:6], W_fast, f[6:], z, r[self.arm], self.est.sigma[self.arm], self.Jw, free)
            self.f_svc_raw = f
            self._lk_update(float(W_fast[2]), z, sp)
        self.f_svc = self.svcp.out(self.f_svc_raw)
        self._lk_output()
        self.t += 1


def make(Env, Cfg, robot: str, seed: int, reward: str = "shaped", lk: LockinConfig | None = None, **kw):
    """Env with the lock-in channel; obs set "svc" (its m̂ slot carries the configured estimate)."""
    cls = type(f"{Env.__name__}_lockin", (LockinMixin, Env), {"lk": lk or LockinConfig()})
    return cls(Cfg(robot=robot, obs="svc", reward=reward, **kw), seed=seed)
