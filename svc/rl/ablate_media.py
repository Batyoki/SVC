"""Side-by-side video of one evaluation episode: the trained policy as is (left) and with its force channel masked
(right, svc/rl/ablate_force.py), same seed, same scene, frame-synchronised.

    MUJOCO_GL=egl python -m svc.rl.ablate_media data/rl/ur5e_leap/current_s2 [--seed 10003]

Without --seed, picks the first seed (from ablate_force.jsonl and eval.json) that succeeds as trained and fails
masked. Writes <run>/media/ablate_ep<seed>/side_by_side.mp4 and README.md.
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path

import numpy as np

from svc.utils.paths import BTP_ROOT


def pick_seed(run: Path) -> int:
    ab = {json.loads(l)["seed"]: json.loads(l)["outcome"] for l in (run / "ablate_force.jsonl").read_text().splitlines()}
    e = json.loads((run / "eval.json").read_text())
    ref = [x["outcome"] for x in e["episodes"] if x["case"] == "full"]
    for i, o in enumerate(ref):
        k = 10_000 + i
        if o == "placed" and ab.get(k, "placed") != "placed":
            return k
    raise SystemExit(f"{run}: no episode that succeeds as trained and fails masked")


def rollout(env, vn, model, sl, seed: int, mask: bool, render):
    o, _ = env.reset(seed=seed, options=dict(demo=False))
    frames, done = [], False
    while not done:
        x = vn.normalize_obs(o[None]).copy()
        if mask:
            x[:, sl] = 0.0
        act, _ = model.predict(x, deterministic=True)
        o, r, te, tr, info = env.step(act[0])
        done = te or tr
        frames.append(render(env))
    return frames, info.get("outcome", "timeout")


def label(frame: np.ndarray, lines: list[str], color) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, im.width, 34 * len(lines) + 10], fill=(255, 255, 255))
    for i, t in enumerate(lines):
        d.text((14, 8 + 34 * i), t, fill=color if i == len(lines) - 1 else (20, 20, 20), font=font)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    import imageio

    from svc.rl.ablate_force import force_slice
    from svc.rl.run_media import load_policy, make_renderer
    run = Path(a.run) if Path(a.run).is_absolute() else BTP_ROOT / a.run
    seed = a.seed or pick_seed(run)
    env, vn, model, meta = load_policy(run, "final")
    sl = force_slice(env)
    render = make_renderer(env, (800, 448))          # multiples of 16: no rescaling by the encoder
    left, oc_l = rollout(env, vn, model, sl, seed, False, render)
    right, oc_r = rollout(env, vn, model, sl, seed, True, render)
    nl, nr = len(left), len(right)
    n = max(nl, nr) + int(1.5 * env.cfg.ctrl_hz)     # hold the end 1.5 s so both outcomes can be read
    left += [left[-1]] * (n - len(left))
    right += [right[-1]] * (n - len(right))
    ok, bad = (20, 130, 80), (200, 70, 30)
    out = run / "media" / f"ablate_ep{seed}"
    out.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(out / "side_by_side.mp4", fps=int(env.cfg.ctrl_hz), codec="libx264", quality=7,
                           pixelformat="yuv420p", macro_block_size=16)
    for i in range(n):
        fl = label(left[i], [f"{meta['obs']} policy, as trained", f"outcome: {oc_l}" if i >= nl - 1 else
                             f"t = {i / env.cfg.ctrl_hz:4.1f} s"], ok if oc_l == "placed" else bad)
        fr = label(right[i], ["same policy, force input masked", f"outcome: {oc_r}" if i >= nr - 1 else
                              f"t = {i / env.cfg.ctrl_hz:4.1f} s"], ok if oc_r == "placed" else bad)
        w.append_data(np.concatenate([fl, np.full((fl.shape[0], 16, 3), 255, np.uint8), fr], axis=1))
    w.close()
    (out / "README.md").write_text(
        f"# Force-masking episode for {run}\n\nSeed {seed}, deterministic, full task. Left: "
        f"as trained ({oc_l}). Right: force features set to their training mean ({oc_r}). "
        f"{meta['task']} / {meta['robot']} / {meta['obs']}, policy {meta['model']}.\n")
    print("wrote", out, oc_l, oc_r)


if __name__ == "__main__":
    main()
