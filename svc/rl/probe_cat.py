"""Supervised probe: is the Current-as-Touch input (raw current + q, last 10 control steps) enough to read payload
mass, and does that reading survive out-of-range masses and sensor drift? (ViperX weight sort, CPU, eval only)

Rules out "PPO just failed to optimise the cat input" (critical review §8.1): here the learned map gets what CaT
never gets, mass labels, on clean training-range episodes. It is compared with the physical estimate m̂ = -F_z / g
(svc channel, no labels) on the same episodes.

Data: svc/rl/eval_lockin.py `run --est passive` files (per episode: true mass, m̂, the last 10-step (i, q) window
of the lifted hold). Fit set = clean, training range, seed0 >= 30000; test sets = every other file (seed0 20000).

    python -m svc.rl.probe_cat            # fits ridge + MLP, writes data/lockin/probe_cat.json and prints the table

Metrics per (realism, range): MAE [kg] and sort accuracy (heavy if mass > 0.185 kg, the midpoint between the
training classes 0.05-0.12 and 0.25-0.35), over episodes that reached the lifted hold.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import glob
import json

import numpy as np

from svc.utils.paths import BTP_ROOT

D = BTP_ROOT / "data" / "lockin"
SPLIT = 0.185


def load(pattern: str):
    rows, wins = [], []
    for f in sorted(glob.glob(str(D / pattern))):
        z = np.load(f)
        r = json.loads(str(z["rows"]))
        rows += r
        wins.append(z["win"])
    if not rows:
        return None
    w = np.concatenate(wins)
    m = np.array([r["mass"] for r in rows])
    g = np.array([r["m_grav"] for r in rows])
    ok = ~np.isnan(w).any(axis=(1, 2)) & ~np.isnan(g)
    return w[ok].reshape(ok.sum(), -1), m[ok], g[ok], ok.mean()


class Ridge:
    def fit(self, X, y, lam=1e-2):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mu) / self.sd
        A = Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (y - y.mean()))
        self.b = y.mean()
        return self

    def predict(self, X):
        return ((X - self.mu) / self.sd) @ self.w + self.b


class MLP:
    def fit(self, X, y, epochs=400, seed=0):
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Z = torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)
        t = torch.tensor(y, dtype=torch.float32)[:, None]
        self.net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 64),
                                       torch.nn.ReLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.AdamW(self.net.parameters(), 1e-3, weight_decay=1e-3)
        for _ in range(epochs):
            perm = torch.randperm(len(Z))
            for i in range(0, len(Z), 64):
                b = perm[i:i + 64]
                loss = torch.nn.functional.mse_loss(self.net(Z[b]), t[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            return self.net(torch.tensor((X - self.mu) / self.sd, dtype=torch.float32)).numpy()[:, 0]


def score(pred, m):
    return dict(mae=float(np.mean(np.abs(pred - m))), sort_acc=float(np.mean((pred > SPLIT) == (m > SPLIT))))


def main():
    fit = load("passive_clean_train_3*.npz")
    assert fit is not None, "no fit set: run eval_lockin run --est passive --realism clean --range train --seed0 30000.."
    Xf, mf, gf, _ = fit
    models = {"ridge (cat input)": Ridge().fit(Xf, mf), "mlp (cat input)": MLP().fit(Xf, mf)}
    print(f"fit set: {len(mf)} lifted episodes")
    aug = load("passive_q_offset_train_3*.npz")       # the obvious fix: train the learned map with encoder offsets too
    if aug is not None:
        Xa, ma = np.concatenate([Xf, aug[0]]), np.concatenate([mf, aug[1]])
        models["mlp + offset aug."] = MLP().fit(Xa, ma)
        print(f"augmented fit set: {len(ma)} lifted episodes (half with encoder offsets)")
    out = {}
    print(f"{'realism':14s} {'range':14s} {'n':>4s} {'lifted':>6s} | {'physical m̂':>18s} | "
          + " | ".join(f"{k:>18s}" for k in models))
    for f in sorted(glob.glob(str(D / "passive_*_20000.npz"))):
        tag = os.path.basename(f)[len("passive_"):-len("_20000.npz")]
        realism, rng = tag, "?"
        for r in ("light_lighter", "heavy_heavier", "gap_narrow", "train"):
            if tag.endswith("_" + r):
                realism, rng = tag[:-len(r) - 1], r
                break
        X, m, g, lifted = load(os.path.basename(f))
        res = {"physical": score(g, m), **{k: score(mod.predict(X), m) for k, mod in models.items()}}
        out[f"{realism}/{rng}"] = dict(n=len(m), lifted=lifted, **res)
        print(f"{realism:14s} {rng:14s} {len(m):4d} {lifted:6.2f} | "
              + " | ".join(f"MAE {v['mae']:.3f} acc {v['sort_acc']:.2f}" for v in res.values()), flush=True)
    (D / "probe_cat.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
