"""Hydra/OmegaConf nodes -> the plain dataclasses the library uses."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from svc.estimator.svc_estimator import EstimatorConfig
from svc.render.overlay import OverlayStyle
from svc.sim.current import RealismConfig
from svc.sim.domain_rand import DRConfig
from svc.sim.probe import ProbeConfig
from svc.sim.scenes import CameraSpec


def _plain(node) -> dict:
    return OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else dict(node)


def probe_config(node) -> ProbeConfig:
    d = _plain(node)
    d["cameras"] = [CameraSpec(**c) for c in d.get("cameras", [])]
    d["dr"] = DRConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.get("dr", {}).items()})
    d["realism"] = RealismConfig(**d.get("realism", {}))
    for k in ("press_depth", "slide_dist", "impact_approach", "impact_time", "push_force", "push_time"):
        if k in d:
            d[k] = tuple(d[k])
    return ProbeConfig(**d)


def estimator_config(node, calib_file: str | None = None) -> EstimatorConfig:
    d = _plain(node)
    if calib_file and Path(calib_file).exists():
        c = OmegaConf.load(calib_file)
        d["sigma_r"] = [float(x) for x in c.sigma_r]
        if "sigma_r_still" in c:
            d["sigma_r_still"] = [float(x) for x in c.sigma_r_still]
    return EstimatorConfig(**d)


def overlay_style(node) -> OverlayStyle:
    return OverlayStyle(**_plain(node))
