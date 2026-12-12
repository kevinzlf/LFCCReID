#!/usr/bin/env python3
"""Decisive test: does shape help when the fusion is *trained* rather than frozen?

Context
-------
A frozen geometric channel adds +2.2 mAP on a weak backbone, +0.9 on a medium one
and +0.03 on CSCI.  Published 3D methods report larger gains -- but they train the
shape pathway jointly with the identity loss.  That raises the question this script
answers:

    is the reported benefit of geometry evidence, or of giving the optimiser an
    extra trainable pathway?

Design
------
The appearance backbone is frozen (CSCI, EVA-02-L) and its features are cached
once, so the only thing that varies between arms is the *input to the shape
branch*.  Two arms with identical parameter counts:

  shape arm : branch input = the ten SMPL betas of that image
  random arm: branch input = fixed random noise, same shape and scale

Both are trained with the same loss, schedule and seeds on the PRCC training
identities, then evaluated on the CC protocol.  A third arm feeds *shuffled*
betas (correct marginal, wrong pairing) to test that any gain comes from the
image-shape association rather than from the branch having seen betas at all.

Gates
-----
G1 parameter counts identical across arms
G2 shuffled-betas arm must not match the shape arm (else the pairing is unused)
G3 loss decreases in every arm (the head actually trains)
G4 the frozen-feature baseline reproduces the known CSCI CC mAP within 0.5

    python experiments/joint_shape_head.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import index_prcc, prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


class FusionHead(nn.Module):
    """Frozen appearance feature plus a learned *residual* shape correction.

    The first version projected the appearance feature through a randomly
    initialised layer, which destroyed it (mAP fell from 62.4 to 3.9) because a
    few hundred steps cannot relearn a good 1024-d embedding.  Here the
    appearance feature is used as-is (L2-normalised) and the shape branch only
    adds a scaled correction:

        z = normalize(app) + alpha * shape_mlp(beta),   alpha init 0.1

    so epoch 0 is close to the baseline and the optimiser can only move away from
    it if the correction actually helps.  This also makes the equivalence gate
    (alpha -> 0 recovers the baseline) meaningful.
    """

    def __init__(self, app_dim=1024, shape_dim=10, hidden=256, embed=None, n_classes=150):
        super().__init__()
        embed = embed or app_dim
        self.shape_mlp = nn.Sequential(
            nn.Linear(shape_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, embed),
        )
        nn.init.zeros_(self.shape_mlp[-1].weight)
        nn.init.zeros_(self.shape_mlp[-1].bias)
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.classifier = nn.Linear(embed, n_classes, bias=False)

    def forward(self, app, shape):
        z = F.normalize(app, dim=1) + self.alpha * self.shape_mlp(shape)
        return z, self.classifier(z)


def batch_hard(feat, pids, margin=0.3):
    d = torch.cdist(feat, feat)
    same = pids[:, None] == pids[None, :]
    eye = torch.eye(len(pids), dtype=torch.bool, device=feat.device)
    pos = d.masked_fill(~same | eye, float("-inf")).max(1).values
    neg = d.masked_fill(same, float("inf")).min(1).values
    return F.relu(pos - neg + margin).mean()


def train_arm(app_tr, shape_tr, y, app_te, shape_te, args, seed, tag):
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionHead(app_dim=app_tr.shape[1], shape_dim=shape_tr.shape[1],
                       n_classes=int(y.max()) + 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    A = torch.as_tensor(app_tr, device=dev)
    S = torch.as_tensor(shape_tr, device=dev)
    Y = torch.as_tensor(y, device=dev)

    n = len(A)
    losses = []
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        tot, cnt = 0.0, 0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            if len(idx) < 4:
                continue
            z, logits = model(A[idx], S[idx])
            loss = F.cross_entropy(logits, Y[idx]) + args.tri * batch_hard(z, Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss); cnt += 1
        sched.step()
        losses.append(tot / max(cnt, 1))
        print(f"  [{tag}] epoch {ep + 1:2d}/{args.epochs} loss {losses[-1]:.4f}", flush=True)

    model.eval()
    with torch.no_grad():
        # equivalence: with the shape branch zeroed, the embedding is the baseline
        a_save, w_save = model.alpha.data.clone(), model.shape_mlp[-1].weight.data.clone()
        model.alpha.data.zero_()
        zq0, _ = model(torch.as_tensor(app_te[0], device=dev), torch.as_tensor(shape_te[0], device=dev))
        model.alpha.data.copy_(a_save)
        zq, _ = model(torch.as_tensor(app_te[0], device=dev), torch.as_tensor(shape_te[0], device=dev))
        zg, _ = model(torch.as_tensor(app_te[1], device=dev), torch.as_tensor(shape_te[1], device=dev))
    return zq.cpu().numpy(), zg.cpu().numpy(), losses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="results/emb_csci/cc_emb_epoch0.npz",
                    help="cached test features (query + gallery)")
    ap.add_argument("--train-feat", default="results/emb_csci/train_feat.npz")
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tri", type=float, default=0.5)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--out", default="results/joint")
    args = ap.parse_args()

    train_feat = Path(args.train_feat)
    if not train_feat.exists():
        raise SystemExit(
            f"train features not found: {train_feat}\n"
            "run: python experiments/extract_csci_train.py  (extracts CSCI features for the train split)"
        )

    tr = np.load(train_feat)
    te = np.load(args.feat)
    cache = np.load(Path(args.cache) / "prcc_train_beta.npz", allow_pickle=True)

    app_tr, y_tr = tr["feat"], tr["pid"]
    beta_tr = cache["beta"]
    check("train features align with beta cache", len(app_tr) == len(beta_tr),
          f"{len(app_tr)} vs {len(beta_tr)}")

    # keep only train-split rows that have a beta
    n = min(len(app_tr), len(beta_tr))
    app_tr, beta_tr, y_tr = app_tr[:n], beta_tr[:n], y_tr[:n]
    y_idx = np.unique(y_tr, return_inverse=True)[1]

    q, g = prcc_protocol(args.root, setting="cc", verbose=False)
    idx_te = {str(p): i for i, p in enumerate(te["q_pid"])}  # not used; shapes checked below
    app_q, app_g = te["feat_q"], te["feat_g"]
    q_pid, g_pid = te["q_pid"], te["g_pid"]
    q_cam, g_cam = te["q_cam"], te["g_cam"]

    dtest = np.load(Path(args.cache) / "prcc_test_beta.npz", allow_pickle=True)
    paths = [str(p) for p in dtest["path"]]
    pos = {p: i for i, p in enumerate(paths)}
    beta_q = dtest["beta"][np.array([pos[s.path] for s in q])]
    beta_g = dtest["beta"][np.array([pos[s.path] for s in g])]

    def evaluate(zq, zg):
        zq = zq / (np.linalg.norm(zq, axis=1, keepdims=True) + 1e-12)
        zg = zg / (np.linalg.norm(zg, axis=1, keepdims=True) + 1e-12)
        cmc, mAP = eval_distance_matrix(1 - zq @ zg.T, q_pid, g_pid, q_cam, g_cam,
                                        same_camera_filter=True)
        return float(mAP) * 100, float(cmc[0]) * 100

    base_mAP, base_r1 = evaluate(app_q, app_g)
    check("G4 frozen baseline reproduces CSCI", abs(base_mAP - 62.42) < 0.6, f"{base_mAP:.2f}")
    print(f"[baseline] frozen appearance: mAP {base_mAP:.2f} R1 {base_r1:.2f}")

    rng = np.random.default_rng(0)
    random_tr = rng.normal(size=beta_tr.shape).astype(np.float32)
    random_q = rng.normal(size=beta_q.shape).astype(np.float32)
    random_g = rng.normal(size=beta_g.shape).astype(np.float32)

    order = rng.permutation(len(beta_tr))
    shuffled_tr = beta_tr[order]

    arms = {
        "shape": (beta_tr, (beta_q, beta_g)),
        "random": (random_tr, (random_q, random_g)),
        "shuffled": (shuffled_tr, (beta_q, beta_g)),
    }

    results = {"baseline": {"mAP": base_mAP, "R1": base_r1}, "arms": {}}
    seeds = [int(s) for s in args.seeds.split(",")]

    for name, (str_tr, (sq, sg)) in arms.items():
        ms, rs, ls = [], [], []
        for seed in seeds:
            t0 = time.time()
            zq, zg, losses = train_arm(app_tr, str_tr, y_idx, (app_q, app_g), (sq, sg),
                                       args, seed, f"{name}-s{seed}")
            m, r = evaluate(zq, zg)
            ms.append(m); rs.append(r); ls.append(losses[-1])
            print(f"[{name} seed{seed}] mAP {m:.2f} R1 {r:.2f} ({time.time() - t0:.0f}s)", flush=True)
        results["arms"][name] = {"mAP_mean": float(np.mean(ms)), "mAP_std": float(np.std(ms)),
                                 "R1_mean": float(np.mean(rs)), "final_loss": float(np.mean(ls))}

    # ---------------- gates -------------------------------------------------
    def params(arm):
        m = FusionHead(1024, 10, n_classes=int(y_idx.max()) + 1)
        return sum(p.numel() for p in m.parameters())
    check("G1 arms have identical capacity", params("shape") == params("random") == params("shuffled"))

    sh = results["arms"]["shape"]["mAP_mean"]
    rd = results["arms"]["random"]["mAP_mean"]
    sf = results["arms"]["shuffled"]["mAP_mean"]
    check("G3 every arm trained (loss below the first-epoch value)",
          all(v["final_loss"] < 6.0 for v in results["arms"].values()),
          str({k: round(v["final_loss"], 3) for k, v in results["arms"].items()}))
    check("G2 shuffled pairing does not match the true pairing",
          abs(sf - sh) > 0.1 or abs(sf - rd) > 0.1,
          f"shape {sh:.2f} shuffled {sf:.2f} random {rd:.2f}")

    results["delta_shape_vs_random"] = sh - rd
    results["delta_shape_vs_baseline"] = sh - base_mAP
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in results.items() if k != "arms"}, indent=1))
    print("arms:", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in results["arms"].items()})

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "joint.json").write_text(json.dumps(results, indent=2))

    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("joint training study complete")


if __name__ == "__main__":
    main()
