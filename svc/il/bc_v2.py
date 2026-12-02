"""bc with demo-count limits, any demo folder and task-config overrides at evaluation (2026-11-22; bc.py untouched).

    python -m svc.il.bc_v2 train --data data/il/weight_sort_vx300s --obs svc --seed 0 --n-demos 50
    python -m svc.il.bc_v2 eval  --data data/il/weight_sort_vx300s --obs svc --seed 0 --n-demos 50 --n 150
    python -m svc.il.bc_v2 eval  --data data/il/weight_sort_vx300s --obs svc --seed 0 --students students \
        --over '{"light": [0.02, 0.05]}' --tag light_lighter --start 20000 --n 100

Students go to <data>/<students>/<obs>[_n<N>]_s<seed>; --students students reuses bc.py's full-data students.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from pathlib import Path

import numpy as np

from svc.il.bc import VARIANTS, build, mlp


def load(data: Path) -> list[dict]:
    eps = []
    for f in sorted(data.glob("demos_*.npz")):
        z = np.load(f, allow_pickle=False)
        n = len({k.split("/")[0] for k in z.files})
        for j in range(n):
            if str(z[f"{j}/outcome"]) != "placed":
                continue
            eps.append({k: z[f"{j}/{k}"] for k in ("base", "svc", "true", "plus", "cur", "q", "act", "seed")})
    eps.sort(key=lambda e: int(e["seed"]))
    return eps


def sdir(a) -> Path:
    tag = f"{a.obs}" + (f"_n{a.n_demos}" if a.n_demos else "") + f"_s{a.seed}"
    return Path(a.data) / a.students / tag


def train(a) -> None:
    import torch
    torch.set_num_threads(a.threads)
    eps = load(Path(a.data))
    rng = np.random.default_rng(a.seed)
    rng.shuffle(eps)
    n_val = max(1, len(eps) // 20)
    val, tr = eps[:n_val], eps[n_val:]
    if a.n_demos:
        tr = tr[:a.n_demos]
    Xtr = np.concatenate([build(e, a.obs) for e in tr])
    Ytr = np.concatenate([e["act"] for e in tr])
    Xva = np.concatenate([build(e, a.obs) for e in val])
    Yva = np.concatenate([e["act"] for e in val])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    torch.manual_seed(a.seed)
    net = mlp(Xtr.shape[1], Ytr.shape[1])
    # same number of gradient steps whatever the data size (small sets get more epochs)
    steps = a.grad_steps
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xt, yt = torch.tensor((Xtr - mu) / sd), torch.tensor(Ytr)
    xv, yv = torch.tensor((Xva - mu) / sd), torch.tensor(Yva)
    g = torch.Generator().manual_seed(a.seed)
    for it in range(steps):
        i = torch.randint(0, len(xt), (min(a.batch, len(xt)),), generator=g)
        loss = ((net(xt[i] + 0.01 * torch.randn_like(xt[i])) - yt[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        vl = float(((net(xv) - yv) ** 2).mean())
    out = sdir(a)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, d_in=Xtr.shape[1], d_out=Ytr.shape[1]), out / "bc.pt")
    (out / "train.json").write_text(json.dumps(dict(obs=a.obs, seed=a.seed, n_demos=len(tr), n_train=len(xt),
                                                    val_mse=vl, grad_steps=steps), indent=1))
    print(f"{out.name}: {len(tr)} demos, {len(xt)} samples, val mse {vl:.4f}", flush=True)


def evaluate(a) -> None:
    import torch
    from svc.il.record_demos import Recorder
    from svc.il.record_demos_v2 import make_env
    torch.set_num_threads(1)
    data = Path(a.data)
    meta = json.loads((data / "meta.json").read_text())
    out = sdir(a)
    ck = torch.load(out / "bc.pt", weights_only=False)
    net = mlp(ck["d_in"], ck["d_out"])
    net.load_state_dict(ck["state"])
    net.eval()
    mu, sd = ck["mu"], ck["sd"]
    H = VARIANTS[a.obs][2]
    over = json.loads(a.over) if a.over else {}
    over = {k: tuple(v) if isinstance(v, list) else v for k, v in over.items()}
    if "realism" in over:                     # real-servo current effects (svc/sim/current.py: RealismConfig)
        from svc.sim.current import RealismConfig
        over["realism"] = RealismConfig(**over["realism"])
    env = make_env(meta["task"], meta["robot"], meta.get("env") or [], over)
    rec = Recorder(env)
    ng = rec.ng

    def ft(fr: dict, rng, bias) -> dict:
        """Real F/T + tactile imperfections on the 'true' block: per-episode offset (drift after tare) + white
        noise, forces/grip in N (block scale 1/5), torques with a 5 cm lever (block scale 1/0.5)."""
        if a.ft_noise <= 0 and a.ft_bias <= 0:
            return fr
        e = bias + rng.normal(0, a.ft_noise, 3 + ng)
        add = np.concatenate([e[:3] / 5.0, rng.normal(0, a.ft_noise + a.ft_bias, 3) * 0.05 / 0.5, e[3:] / 5.0])
        fr["true"] = (fr["true"] + add).astype(np.float32)
        return fr

    rows = []
    for k in range(a.start, a.start + a.n):
        rec.reset()
        o, _ = env.reset(seed=k, options=dict(demo=False, replay=True))
        frng = np.random.default_rng(k + 777)
        fbias = frng.normal(0, a.ft_bias, 3 + ng) if a.ft_bias > 0 else np.zeros(3 + ng)
        frames = [ft(rec.frame(o), frng, fbias)]
        done = False
        while not done:
            win = frames[-H:]
            fr = {key: np.stack([f[key] for f in win]) for key in win[0]}
            x = build(fr, a.obs)[-1]
            with torch.no_grad():
                act = net(torch.tensor(((x - mu) / sd)[None], dtype=torch.float32))[0].numpy()
            o, r, term, trunc, info = env.step(act)
            done = term or trunc
            if not done:
                frames.append(ft(rec.frame(o), frng, fbias))
        rows.append(dict(seed=k, outcome=info.get("outcome", "timeout"), heavy=bool(getattr(env, "heavy", False)),
                         mass=float(info.get("mass", 0.0)), max_grip=float(info.get("max_grip", 0.0))))
    oc = [r["outcome"] for r in rows]
    pl, wb = oc.count("placed"), oc.count("wrong_bin")
    summ = dict(obs=a.obs, seed=a.seed, n_demos=a.n_demos, tag=a.tag, ft_noise=a.ft_noise, ft_bias=a.ft_bias, over={k: str(v) for k, v in over.items()}, n=len(rows), placed=pl / len(rows),
                tray_acc=pl / max(1, pl + wb), outcomes={o: oc.count(o) / len(rows) for o in sorted(set(oc))})
    name = f"eval_{a.tag + '_' if a.tag else ''}{a.start}_{a.n}.json"
    (out / name).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "eval"])
    p.add_argument("--data", required=True)
    p.add_argument("--students", default="students_v2")
    p.add_argument("--obs", required=True, choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-demos", type=int, default=0)
    p.add_argument("--grad-steps", type=int, default=3400)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--start", type=int, default=10000)
    p.add_argument("--over", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--ft-noise", type=float, default=0.0, help="F/T + tactile white noise [N] at evaluation")
    p.add_argument("--ft-bias", type=float, default=0.0, help="F/T + tactile per-episode offset std [N]")
    a = p.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
