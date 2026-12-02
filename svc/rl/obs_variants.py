"""Observation variants on top of GraspEnv's five base sets (svc/rl/grasp_env.py: OBS_SETS), added 2026-11-13 to
close three gaps of the comparison (report/review/critical_review_2026-11-13.md, 3.1, 3.2, 3.5):

  cat          "Current as Touch"-style baseline (Ma et al., arXiv:2607.03529): raw, unfiltered motor current and
               joint positions over the last H = 10 control steps, no force model; the network learns the rest.
               (Their policy is ACT behaviour cloning on hardware; here it is the same input recipe under our PPO.)
  svc_h10      the svc channel (wrench, grip forces, m̂, onset, P(contact), σ_F) over the last 10 control steps:
               every earlier policy was memoryless, which handicaps signals whose information is in their change.
  oracle_plus  the oracle (true wrench + true grip forces) plus the same four derived features computed from ground
               truth: true payload mass once held and lifted, true upward force jump, true contact flag, σ_F = 0.
               The plain oracle never had the mass, so "svc beats the oracle" on weight sorting was a feature effect;
               this is the fair upper bound.
  oracle_plus_h10, cat_h20     the obvious combinations, for the next round.

Layout: [base observation | oracle_plus extras | force-frame history | joint-position history (cat only)]. The
base observation ends in its force tail, so the whole force-derived part is one contiguous block; force_index()
returns it for svc/rl/ablate_force.py (cat: current only, not the joint positions).

Made by svc.rl.tasks.make(); every other module (train_ppo, evaluation, media, ablations) sees an ordinary env.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

# name -> (base obs set, history length H in control steps, oracle-derived extras)
VARIANTS = {
    "cat": ("current", 10, False),
    "cat_h20": ("current", 20, False),
    "svc_h10": ("svc", 10, False),
    "oracle_plus": ("oracle", 1, True),
    "oracle_plus_h10": ("oracle", 10, True),
}
N_PLUS = 4          # true m [kg], true upward force jump [N], contact flag, σ_F = 0 (same order/scale as svc's extras)
PLUS_SCALE = np.array([2.0, 0.2, 1.0, 0.2])


def base_tail(env) -> int:
    """Length of the base set's force tail (svc/rl/grasp_env.py: GraspEnv._obs)."""
    from svc.rl.grasp_env import N_EXTRA
    n_force = 6 + (4 if env.hand else 1)
    return {"svc": n_force + N_EXTRA, "svc_basic": n_force, "oracle": n_force, "current": env.idx.n,
            "blind": 0}[env.cfg.obs]


class VariantMixin:
    """Mixed in front of a task's env class; overrides _obs only (plus history reset)."""

    variant: str = ""

    def _variant_init(self) -> None:
        base, self.v_H, self.v_plus = VARIANTS[self.variant]
        self.v_tail = base_tail(self)
        self.v_frame = self.v_tail + (N_PLUS if self.v_plus else 0)
        self.v_q = self.variant.startswith("cat")
        self.n_base = self.n_obs
        self.n_obs = self.n_base + (N_PLUS if self.v_plus else 0) + (self.v_H - 1) * (
            self.v_frame + (self.idx.n if self.v_q else 0))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.n_obs,), np.float32)
        self._v_clear()

    def _v_clear(self) -> None:
        self.v_hist, self.v_qhist, self.v_t = [], [], None
        self.v_mass, self.v_fz, self.v_pt, self.v_pcache = 0.0, None, None, None

    def reset(self, *, seed=None, options=None):
        self._v_clear()
        return super().reset(seed=seed, options=options)

    def _plus(self) -> np.ndarray:
        """Ground-truth versions of svc's m̂, onset, P(contact), σ_F (svc/rl/svc_channel.py), same scaling."""
        if getattr(self, "v_pt", None) == self.t and getattr(self, "v_pcache", None) is not None:
            return self.v_pcache                                # _obs called twice in one control step
        ng = 4 if self.hand else 1
        f = self.f_true
        grip = float(f[6:6 + ng].sum() if self.hand else f[6])
        if grip > self.cfg.svc_plus.grip_hold and getattr(self, "lifted", False):
            self.v_mass = float(self.mass)                      # known from the first lifted, held step on
        fz = float(f[2])
        jump = 0.0 if self.v_fz is None else max(0.0, fz - self.v_fz)
        self.v_fz = fz
        contact = float(np.linalg.norm(f[:3]) > 0.5 or grip > 0.5)
        self.v_pt, self.v_pcache = self.t, np.array([self.v_mass, jump, contact, 0.0]) * PLUS_SCALE
        return self.v_pcache

    def _obs(self) -> np.ndarray:
        o = super()._obs()
        frame = o[self.n_base - self.v_tail:]
        if self.v_plus:
            plus = self._plus().astype(np.float32)
            o = np.concatenate([o, plus])
            frame = np.concatenate([frame, plus])
        H = self.v_H
        if H > 1:
            q = self.meas[0].astype(np.float32)
            if self.v_t is not None and self.v_t == self.t and self.v_hist:   # same control step: replace
                self.v_hist[-1], self.v_qhist[-1] = frame, q
            else:
                self.v_hist.append(frame)
                self.v_qhist.append(q)
            self.v_t = self.t
            if len(self.v_hist) < H:                                        # pad with the first frame
                self.v_hist = [self.v_hist[0]] * (H - len(self.v_hist)) + self.v_hist
                self.v_qhist = [self.v_qhist[0]] * (H - len(self.v_qhist)) + self.v_qhist
            self.v_hist, self.v_qhist = self.v_hist[-H:], self.v_qhist[-H:]
            past = self.v_hist[-2::-1]                                      # t-1, t-2, ... (newest first)
            parts = [o, *past]
            if self.v_q:
                parts += self.v_qhist[-2::-1]
            o = np.concatenate(parts)
        return o.astype(np.float32)

    def force_index(self, part: str = "all") -> np.ndarray:
        """Indices of the force-derived inputs: 'all', or for svc/oracle_plus frames 'wrench' / 'extra'."""
        start = self.n_base - self.v_tail
        frames = [np.arange(start, start + self.v_tail)]
        if self.v_plus:
            frames[0] = np.concatenate([frames[0], np.arange(self.n_base, self.n_base + N_PLUS)])
        h0 = self.n_base + (N_PLUS if self.v_plus else 0)
        for k in range(self.v_H - 1):
            frames.append(np.arange(h0 + k * self.v_frame, h0 + (k + 1) * self.v_frame))
        if part == "all":
            return np.concatenate(frames)
        n_ex = N_PLUS if self.v_plus else (4 if self.cfg.obs == "svc" else 0)
        if not n_ex:
            raise SystemExit(f"--part {part} needs a frame with derived features (svc_h10, oracle_plus*)")
        pick = (lambda fr: fr[-n_ex:]) if part == "extra" else (lambda fr: fr[:-n_ex])
        return np.concatenate([pick(fr) for fr in frames])


def make(Env, Cfg, variant: str, robot: str, seed: int, reward: str, **kw):
    base = VARIANTS[variant][0]
    cls = type(f"{Env.__name__}_{variant}", (VariantMixin, Env), {"variant": variant})
    env = cls(Cfg(robot=robot, obs=base, reward=reward, **kw), seed=seed)
    env._variant_init()
    return env
