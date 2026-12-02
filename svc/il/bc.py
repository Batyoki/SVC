"""Behaviour cloning on the recorded demos (svc/il/record_demos.py), one student per sensor, same demos (2026-11-20).

Students differ only in what they observe; demos, teacher actions, network and training are identical.

  blind        camera + proprioception only
  current      + raw motor current (one frame)
  cat          Current as Touch recipe: raw current + joint positions over the last 10 control steps
  oracle       + simulator wrench and grip force (a real F/T + tactile sensor)
  oracle_h10   the same over the last 10 steps
  svc          + our sensorless contact channel (wrench, grip, m̂, onset, P(contact), σ_F from current)
  svc_h10      the same over the last 10 steps
  oracle_plus  + true wrench, grip and true mass (the teacher's privileged input: upper bound)

    python -m svc.il.bc train --data data/il/weight_sort_vx300s --obs svc --seed 0
    python -m svc.il.bc eval  --data data/il/weight_sort_vx300s --obs svc --seed 0 [--n 150]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from pathlib import Path

import numpy as np

# name -> (current-frame parts, history parts, history length)
VARIANTS = {
    "blind": (["base"], [], 1),
    "current": (["base", "cur"], [], 1),
    "cat": (["base", "cur"], ["cur", "q"], 10),
    "oracle": (["base", "true"], [], 1),
    "oracle_h10": (["base", "true"], ["true"], 10),
    "svc": (["base", "svc"], [], 1),
    "svc_h10": (["base", "svc"], ["svc"], 10),
    "oracle_plus": (["base", "true", "plus"], [], 1),
}


def build(fr: dict, obs: str) -> np.ndarray:
    """Observation at every step of a sequence of frames (dict of (T, d) arrays). History: t-1 .. t-H+1, newest first,
    padded with the first frame (as svc/rl/obs_variants.py)."""
    now, hist, H = VARIANTS[obs]
    T = len(fr["base"])
    parts = [fr[k] for k in now]
    for k in hist:
        x = fr[k]
        for lag in range(1, H):
            idx = np.maximum(np.arange(T) - lag, 0)
            parts.append(x[idx])
    return np.concatenate(parts, axis=1).astype(np.float32)


def load(data: Path, only_placed: bool = True) -> list[dict]:
    eps = []
    for f in sorted(data.glob("demos_*.npz")):
        z = np.load(f, allow_pickle=False)
        n = len({k.split("/")[0] for k in z.files})
        for j in range(n):
            e = {k: z[f"{j}/{k}"] for k in ("base", "svc", "true", "plus", "cur", "q", "act", "outcome", "seed", "heavy")}
            if only_placed and str(e["outcome"]) != "placed":
                continue
            eps.append(e)
    return eps


def mlp(d_in: int, d_out: int):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(d_in, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256),
                         nn.ReLU(), nn.Linear(256, d_out), nn.Tanh())


def run_dir(data: Path, obs: str, seed: int) -> Path:
    return data / "students" / f"{obs}_s{seed}"


def train(a) -> None:
    import torch
    torch.set_num_threads(a.threads)
    data = Path(a.data)
    eps = load(data)
    rng = np.random.default_rng(a.seed)
    rng.shuffle(eps)
    n_val = max(1, len(eps) // 20)
    X = [build(e, a.obs) for e in eps]
    Y = [e["act"] for e in eps]
    Xtr, Ytr = np.concatenate(X[n_val:]), np.concatenate(Y[n_val:])
    Xva, Yva = np.concatenate(X[:n_val]), np.concatenate(Y[:n_val])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-3
    torch.manual_seed(a.seed)
    net = mlp(Xtr.shape[1], Ytr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    xt, yt = torch.tensor((Xtr - mu) / sd), torch.tensor(Ytr)
    xv, yv = torch.tensor((Xva - mu) / sd), torch.tensor(Yva)
    log = []
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for b in range(0, len(xt), a.batch):
            i = perm[b:b + a.batch]
            loss = ((net(xt[i] + 0.01 * torch.randn_like(xt[i])) - yt[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            vl = float(((net(xv) - yv) ** 2).mean())
        log.append(vl)
    out = run_dir(data, a.obs, a.seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, d_in=Xtr.shape[1], d_out=Ytr.shape[1]), out / "bc.pt")
    (out / "train.json").write_text(json.dumps(dict(obs=a.obs, seed=a.seed, n_eps=len(eps), n_train=len(xt),
                                                    val_mse=log), indent=1))
    print(f"{a.obs} s{a.seed}: {len(eps)} demos, {len(xt)} samples, val mse {log[-1]:.4f}", flush=True)


def evaluate(a) -> None:
    import torch
    from svc.il.record_demos import Recorder, make_env
    torch.set_num_threads(1)
    data = Path(a.data)
    meta = json.loads((data / "meta.json").read_text())
    out = run_dir(data, a.obs, a.seed)
    ck = torch.load(out / "bc.pt", weights_only=False)
    net = mlp(ck["d_in"], ck["d_out"])
    net.load_state_dict(ck["state"])
    net.eval()
    mu, sd = ck["mu"], ck["sd"]
    H = VARIANTS[a.obs][2]
    env = make_env(meta["task"], meta["robot"], meta["env"])
    rec = Recorder(env)
    rows = []
    for k in range(a.start, a.start + a.n):
        rec.reset()
        o, _ = env.reset(seed=k, options=dict(demo=False, replay=True))
        frames = [rec.frame(o)]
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
                frames.append(rec.frame(o))
        rows.append(dict(seed=k, outcome=info.get("outcome", "timeout"), heavy=bool(getattr(env, "heavy", False)),
                         mass=float(info.get("mass", 0.0))))
    oc = [r["outcome"] for r in rows]
    summ = dict(obs=a.obs, seed=a.seed, n=len(rows), placed=oc.count("placed") / len(rows),
                wrong_bin=oc.count("wrong_bin") / len(rows),
                tray_acc=oc.count("placed") / max(1, oc.count("placed") + oc.count("wrong_bin")),
                outcomes={o: oc.count(o) / len(rows) for o in sorted(set(oc))})
    (out / f"eval_{a.start}_{a.n}.json").write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "eval"])
    p.add_argument("--data", default="data/il/weight_sort_vx300s")
    p.add_argument("--obs", required=True, choices=list(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--start", type=int, default=10000)
    a = p.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)


if __name__ == "__main__":
    main()
