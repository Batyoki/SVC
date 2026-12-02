"""Train the learned likelihood term on estimator outputs (residuals) + ground-truth contacts.

python scripts/train_learned.py robot=vx300s n_episodes=200      (GPU used when available)
Run scripts/eval_estimator.py first: it stores the residual and the GT surface index for every step.
Validation holds out whole episodes (the last 10%), because overlapping windows of one episode are near-duplicates.
The training episodes are saved in the checkpoint so evaluation can be checked to use other episodes.
"""

from pathlib import Path

import hydra
import numpy as np
import torch
from torch import nn

from svc.data.episode_store import read_episode
from svc.estimator.dynamics import NominalDynamics
from svc.estimator.learned import ContactPriorNet, make_windows
from svc.robots.spec import load_robot_spec
from svc.robots.surface import build_surfaces
from svc.utils.config import estimator_config


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg):
    spec = load_robot_spec(cfg.robot)
    ecfg = estimator_config(cfg.estimator, cfg.calib_file)
    dyn = NominalDynamics(spec)
    surfaces = build_surfaces(dyn.model, dyn.data, dyn.idx, seed=ecfg.seed)  # same seed as the estimator
    groups = list(surfaces)
    K = len(next(iter(surfaces.values())).anchors)
    H = ecfg.history

    Xs, As, Ws, sources = [], [], [], []
    for ef in sorted(Path(cfg.est_dir).rglob("ep_*.h5"))[: cfg.n_episodes]:
        est, eattrs = read_episode(ef, keys=["residual"] + [f"{g}/gt_index" for g in groups])
        arrays, _ = read_episode(eattrs["source"], keys=["q", "qd"] + [f"gt/{g}/active" for g in groups])
        feats = np.concatenate([est["residual"], arrays["q"], arrays["qd"]], axis=1)
        act = np.stack([arrays[f"gt/{g}/active"] for g in groups], 1).astype(bool)
        anc = np.stack([np.where(est[f"{g}/gt_index"] >= 0, surfaces[g].anchor_of[est[f"{g}/gt_index"]], -1)
                        for g in groups], 1)
        X, A, W = make_windows(feats, act, anc, H)
        Xs.append(X), As.append(A), Ws.append(W), sources.append(str(eattrs["source"]))
    if len(Xs) < 2:
        raise SystemExit("need at least 2 episodes: validation holds out whole episodes")
    n_val_ep = max(1, len(Xs) // 10)
    ep_of = np.concatenate([np.full(len(x), i) for i, x in enumerate(Xs)])
    X, A, W = np.concatenate(Xs), np.concatenate(As), np.concatenate(Ws)
    is_val = ep_of >= len(Xs) - n_val_ep
    Xtr = X[~is_val].reshape(-1, X.shape[-1])
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    print(f"{len(X)} windows from {len(Xs)} episodes ({n_val_ep} held out), "
          f"contact rate per group {A.mean(0).round(3)}")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    net_kw = dict(n_in=X.shape[-1], groups=groups, n_anchors=K)
    net = ContactPriorNet(**net_kw).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.as_tensor((X - mean) / std, dtype=torch.float32)
    At, Wt = torch.as_tensor(A, dtype=torch.float32), torch.as_tensor(W, dtype=torch.long)
    val, tr = torch.as_tensor(np.flatnonzero(is_val)), torch.as_tensor(np.flatnonzero(~is_val))
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss(ignore_index=-1)

    def loss_on(ix):
        x, a, w = Xt[ix].to(dev), At[ix].to(dev), Wt[ix].to(dev)
        c, logits = net(x)
        return bce(c, a) + ce(logits.reshape(-1, K), w.reshape(-1)), c, logits, a, w

    best = (float("inf"), -1, None)
    for epoch in range(int(cfg.get("epochs", 20))):
        net.train()
        for b in tr[torch.randperm(len(tr))].split(256):
            loss, *_ = loss_on(b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl, c, logits, a, w = loss_on(val)
            det = ((c > 0) == (a > 0.5)).float().mean().item()
            m = w >= 0
            top1 = (logits.argmax(-1)[m] == w[m]).float().mean().item() if m.any() else float("nan")
        print(f"epoch {epoch:02d} val loss {vl.item():.3f} detect acc {det:.3f} anchor top1 {top1:.3f}", flush=True)
        if vl.item() < best[0]:   # early stopping on held-out episodes: keep the best epoch, not the last
            best = (vl.item(), epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    base = float(1 - A[is_val].mean())
    print(f"kept epoch {best[1]} (val loss {best[0]:.3f}); trivial no-contact detect acc on val {base:.3f}", flush=True)

    out = Path(cfg.data_root) / "models" / f"{spec.name}_learned.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=net.state_dict(), meta=dict(net=net_kw, mean=mean.tolist(), std=std.tolist(),
                                                           history=H, surface_seed=ecfg.seed, best_epoch=best[1],
                                                           train_sources=sources[: len(sources) - n_val_ep],
                                                           val_sources=sources[len(sources) - n_val_ep:])), out)
    print("saved", out)


if __name__ == "__main__":
    main()
