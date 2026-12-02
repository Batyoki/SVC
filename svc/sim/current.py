"""Simulated Dynamixel proprioception: present current, position and velocity as the servo reports them."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from svc.estimator.dynamics import passive_gravcomp
from svc.robots.spec import RobotIndex


@dataclass
class RealismConfig:
    """Real-servo effects the nominal sensor model leaves out (all off by default, so existing episodes are
    reproduced bit-for-bit). Sensor-side effects live in ServoSensors; physics-side ones (load-dependent
    gear friction, gripper effort limit) are applied to the simulated robot in svc/sim/probe.py."""
    current_lag_tau: float = 0.0     # first-order lag of the reported current [s] (register filtering)
    stale_prob: float = 0.0          # probability a bus read returns the previous packet (jitter / drops)
    current_bias_std: float = 0.0    # constant Hall-sensor offset per joint [A]
    current_bias_walk: float = 0.0   # random walk of that offset [A/√s]
    kt_drift_per_min: float = 0.0    # fractional k_t drop per minute (winding heats up)
    q_offset_std: float = 0.0        # encoder zero offset per joint [rad]
    load_friction: float = 0.0       # Coulomb friction grows by this fraction per N m of motor torque
    gripper_force_limit: float = 0.0 # gripper actuator effort limit [N] (0 = model default); PWM-mode squeeze
    # Wave C (2026-11-28): effects the manual lists as unmodelled (all off by default)
    backlash_ms: float = 0.0         # gear backlash: after the motor torque reverses sign, the gears cross the play
                                     # for this long and the current carries no load torque (only noise) [ms]
    backlash_tau_min: float = 0.05   # |τ_m| below this [N m] does not count as a reversal (noise would trigger it)
    pid_hunt_amp: float = 0.0        # servo position-PID limit cycle: sinusoidal current ripple per joint [A]
    pid_hunt_hz: float = 8.0         # its frequency [Hz] (random phase per joint)
    friction_temp_per_min: float = 0.0  # joint friction grows by this fraction per minute as the gearbox warms


class ServoSensors:
    """i = τ_m / k_t + noise, quantised to the register resolution; τ_m is what the motor actually produced
    (actuator force, plus any gravity compensation the model applies on the motor's behalf)."""

    def __init__(self, idx: RobotIndex, kt_true: np.ndarray, rng: np.random.Generator, noise_scale: float = 1.0,
                 realism: RealismConfig | None = None, dt: float = 0.005):
        self.idx, self.kt, self.rng = idx, np.asarray(kt_true, float), rng
        c, e = idx.spec.current, idx.spec.encoder
        self.i_lsb, self.i_std = np.asarray(c.lsb, float), np.asarray(c.noise_std, float) * noise_scale  # per joint ok
        self.q_lsb, self.qd_lsb, self.qd_std = e.q_lsb, e.qd_lsb, e.qd_noise_std * noise_scale
        self.fx, self.dt, self.t = realism or RealismConfig(), dt, 0.0
        n = len(self.kt)
        # draw only what is switched on, so the default random stream is unchanged
        self.bias = rng.normal(0, self.fx.current_bias_std, n) if self.fx.current_bias_std > 0 else np.zeros(n)
        self.q_off = rng.normal(0, self.fx.q_offset_std, n) if self.fx.q_offset_std > 0 else np.zeros(n)
        self.i_filt, self.last = None, None
        # Wave C state: drawn only when switched on, so the default random stream is unchanged
        self.hunt_phase = rng.uniform(0, 2 * np.pi, n) if self.fx.pid_hunt_amp > 0 else np.zeros(n)
        self.tau_sign, self.cross_left = np.zeros(n), np.zeros(n)

    def motor_torque(self, model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
        return self.idx.reduce(data.qfrc_actuator + passive_gravcomp(model, data))

    def read(self, model: mujoco.MjModel, data: mujoco.MjData):
        fx = self.fx
        tau_m = self.motor_torque(model, data)
        self.t += self.dt
        kt = self.kt * (1 - fx.kt_drift_per_min * self.t / 60.0)
        i_true = tau_m / kt
        if fx.current_lag_tau > 0:
            a = self.dt / (fx.current_lag_tau + self.dt)
            self.i_filt = i_true if self.i_filt is None else self.i_filt + a * (i_true - self.i_filt)
            i_true = self.i_filt
        if fx.current_bias_walk > 0:
            self.bias = self.bias + self.rng.normal(0, fx.current_bias_walk * np.sqrt(self.dt), self.bias.shape)
        if fx.backlash_ms > 0:
            s = np.where(np.abs(tau_m) > fx.backlash_tau_min, np.sign(tau_m), 0.0)
            flip = (s != 0) & (self.tau_sign != 0) & (s != self.tau_sign)
            self.cross_left = np.where(flip, fx.backlash_ms / 1000.0, np.maximum(self.cross_left - self.dt, 0.0))
            self.tau_sign = np.where(s != 0, s, self.tau_sign)
            i_true = np.where(self.cross_left > 0, 0.0, i_true)
        if fx.pid_hunt_amp > 0:
            i_true = i_true + fx.pid_hunt_amp * np.sin(2 * np.pi * fx.pid_hunt_hz * self.t + self.hunt_phase)
        i = i_true + self.bias + self.rng.normal(0, self.i_std, tau_m.shape)
        i = np.round(i / self.i_lsb) * self.i_lsb
        q = np.round((self.idx.q(data) + self.q_off) / self.q_lsb) * self.q_lsb
        qd = self.idx.qd(data) + self.rng.normal(0, self.qd_std, tau_m.shape)
        qd = np.round(qd / self.qd_lsb) * self.qd_lsb
        out = (q, qd, i, tau_m)
        if fx.stale_prob > 0:
            if self.last is not None and self.rng.random() < fx.stale_prob:
                out = (*self.last[:3], tau_m)      # the host sees the previous packet; the motor still acts
            self.last = out
        return out
