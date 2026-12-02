"""Render the oracle control datasets (svc/render/conditions_v2.py) for LIBERO-Object on CPU (svc-libero env).

    ~/.conda/envs/svc-libero/bin/python -m svc.data.render_controls --condition oracle_fingers [--tasks 0 1 ...]
        -> data/xeval_stage/policy_datasets_v2/libero_object/<condition>/   (shared disk, like oracle_nm)

Same procedure as `svc.data.libero_replay render`: copy each task's official demo file, drop the demos whose replay
failed or diverged (the same exclusion every condition uses), redraw both cameras from the logged ground truth with
the v2 overlay style (arrows capped at 15 % of the width). No estimator output is needed: the controls draw the
simulator's true contacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np

from svc.data.episode_store import read_episode
from svc.data.libero_replay import CAMERAS
from svc.render.camera import PinholeCamera
from svc.render.conditions_v2 import CONTROLS, render_condition
from svc.render.overlay import OverlayStyle
from svc.utils.paths import BTP_ROOT, git_hash

LOGS = BTP_ROOT / "data" / "libero_logs" / "libero_object"


def render(condition: str, tasks, out: Path, max_state_err: float = 0.25, arrow_max_frac: float = 0.15) -> None:
    from libero.libero import benchmark, get_libero_path
    assert condition in CONTROLS, (condition, list(CONTROLS))
    style = OverlayStyle(arrow_max_frac=arrow_max_frac)
    bench = benchmark.get_benchmark_dict()["libero_object"]()
    for t in tasks:
        src = os.path.join(get_libero_path("datasets"), bench.get_task_demonstration(t))
        dst = out / "libero_object" / condition / bench.get_task_demonstration(t)
        if dst.exists():
            print("exists", dst, flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.hdf5")
        with h5py.File(src, "r") as fi, h5py.File(tmp, "w") as fo:
            for k, v in fi.attrs.items():
                fo.attrs[k] = v
            fi.copy("data", fo)
            for d in list(fo["data"].keys()):
                arrays, attrs = read_episode(LOGS / f"task{t:02d}_{d}.h5")
                if not attrs["replay_success"] or attrs["max_state_err"] > max_state_err:
                    del fo[f"data/{d}"]
                    continue
                groups = attrs["groups"]
                for key in CAMERAS:
                    imgs = fo[f"data/{d}/obs/{key}"][()]
                    K, Ts, steps = (arrays[f"cameras/{key}/{x}"] for x in ("K", "T_cam_world", "step"))
                    new = np.empty_like(imgs)
                    state = {}
                    for i, (im, T, k) in enumerate(zip(imgs, Ts, steps)):
                        k = int(k)
                        cam = PinholeCamera(K, T, im.shape[1], im.shape[0])
                        frame = dict(gt={g: dict(active=bool(arrays[f"gt/{g}/active"][k]), pos=arrays[f"gt/{g}/pos"][k],
                                                 force=arrays[f"gt/{g}/force"][k]) for g in groups},
                                     ee={g: arrays[f"ee/{g}/xpos"][k] for g in groups})
                        drawn, _ = render_condition(condition, im[::-1].copy(), cam, frame, style, state=state)
                        new[i] = drawn[::-1]
                    fo[f"data/{d}/obs/{key}"][...] = new
            fo.attrs["svc_control"] = json.dumps(dict(condition=condition, params=CONTROLS[condition], git=git_hash()))
        tmp.rename(dst)
        print(dst, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=sorted(CONTROLS))
    ap.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    ap.add_argument("--out", default=str(BTP_ROOT / "data" / "xeval_stage" / "policy_datasets_v2"))
    a = ap.parse_args()
    render(a.condition, a.tasks, Path(a.out))


if __name__ == "__main__":
    main()
