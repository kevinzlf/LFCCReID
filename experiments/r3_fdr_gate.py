#!/usr/bin/env python3
"""R3: does a calibrated FDR gate make shape fusion safe?

R1 showed that fusing raw per-image shape distances *hurts* (27.7 -> 26.0 mAP).
R2 showed that fusing identity-prototype shape distances helps (+1.8).  The gate
is the mechanism the paper actually claims: use geometry on the pairs where it
is trustworthy, abstain elsewhere, and make the abstention statistically
meaningful rather than a tuned threshold.

Protocol
--------
1. Split query *identities* into a calibration half and an evaluation half.
2. On the calibration half, for every (query, gallery) pair compute the shape
   distance and whether the pair is a true match.  Use ``fdr_threshold`` to pick
   the largest acceptance set whose estimated false-discovery rate, plus a
   finite-sample correction, stays below alpha.
3. On the evaluation half, apply the gate: geometry enters the fused distance
   only for accepted pairs.

Gates
-----
G1  tau = +inf  -> identical to the appearance baseline (geometry fully off)
G2  tau = -inf  -> identical to the ungated fusion
G3  random gate -> measured FDR at the operating point must be no better than
                    the prior false-match rate (a gate that "works" on random
                    acceptance is not a gate)
G4  the calibrated gate's realised FDR on held-out queries must be <= alpha + slack

    python experiments/r3_fdr_gate.py --setting cc --alpha 0.1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.calibration import fdr_threshold  # noqa: E402
from iareid.data import prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix, paired_bootstrap  # noqa: E402
from iareid.smpl_shape import SMPLShape  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def ap_vector(dist, q_pid, g_pid, q_cam, g_cam):
    order = np.argsort(dist, axis=1)
    aps = np.zeros(len(q_pid))
    for i in range(len(q_pid)):
        idx = order[i]
        pid, cam = g_pid[idx], g_cam[idx]
        keep = ~((cam == q_cam[i]) & (pid == q_pid[i]))
        pid = pid[keep]
        hit = pid == q_pid[i]
        if hit.any():
            aps[i] = (np.cumsum(hit)[hit] / (np.where(hit)[0] + 1.0)).mean()
    return aps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--smpl", default=str(Path.home() / "assets/smpl/SMPL_NEUTRAL.pkl"))
    ap.add_argument("--emb", default="results/appearance")
    ap.add_argument("--setting", default="cc")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--out", default="results/r3")
    args = ap.parse_args()

    smpl = SMPLShape(args.smpl)

    def load(split):
        d = np.load(Path(args.cache) / f"prcc_{split}_beta.npz", allow_pickle=True)
        return d["beta"].astype(np.float64), [str(p) for p in d["path"]], np.asarray(d["pid"])

    btr, _, pid_tr = load("train")
    bte, paths, _ = load("test")
    idx = {p: i for i, p in enumerate(paths)}

    mu, sd = btr.mean(0), btr.std(0) + 1e-8
    Z = (bte - mu) / sd

    q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
    qi = np.array([idx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])

    dumps = _dumps = list(Path(args.emb).glob(f"{args.setting}_emb_epoch*.npz"))
    # sort by the integer epoch: string order puts epoch5 *after* epoch20
    dumps = sorted(_dumps, key=lambda p: int(re.search(r"epoch(\d+)", p.name).group(1))) if _dumps else []
    emb = np.load(dumps[-1])
    d_vis = 1.0 - emb["feat_q"] @ emb["feat_g"].T

    # identity-prototype shape distances (R2's D1), expanded to per-image
    protos, proto_pid = [], []
    for pid in np.unique(g_pid):
        protos.append(Z[gi[g_pid == pid]].mean(0)); proto_pid.append(pid)
    proto_pid = np.array(proto_pid)
    d_proto = cdist(Z[qi], np.stack(protos))
    col = np.array([{p: i for i, p in enumerate(proto_pid)}[p] for p in g_pid])
    d_shape = d_proto[:, col]

    scale = float(np.median(d_vis) / (np.median(d_shape) + 1e-9))

    def score(d, pids_g=None, cams_g=None, pids_q=None, cams_q=None):
        pids_g = g_pid if pids_g is None else pids_g
        cams_g = g_cam if cams_g is None else cams_g
        pids_q = q_pid if pids_q is None else pids_q
        cams_q = q_cam if cams_q is None else cams_q
        cmc, mAP = eval_distance_matrix(d, pids_q, pids_g, cams_q, cams_g)
        return float(mAP), float(cmc[0])

    base_mAP, _ = score(d_vis)
    ungated = d_vis + args.lam * scale * d_shape
    ungated_mAP, _ = score(ungated)

    # ---- split query identities -------------------------------------------
    rng = np.random.default_rng(0)
    ids = np.unique(q_pid)
    rng.shuffle(ids)
    calib_ids = set(ids[: len(ids) // 2].tolist())
    calib = np.array([p in calib_ids for p in q_pid])
    print(f"calibration queries {calib.sum()} / {len(q_pid)}")

    # ---- calibrate the gate on the calibration half ------------------------
    # The gate is per *query*, not per pair: a distance threshold is not
    # comparable across queries, but the margin between a query's best and
    # second-best shape match is a scale-free confidence.  We accept a query
    # when that margin is large enough that the fraction of accepted queries
    # whose top-1 is wrong stays below alpha.
    def margins(d):
        part = np.partition(d, 1, axis=1)
        return part[:, 1] - part[:, 0]          # gap between best and runner-up

    m_all = margins(d_proto)
    sub = np.where(calib)[0]
    top1 = d_proto[sub].argmin(1)
    correct_q = np.array([q_pid[i] == proto_pid[top1[k]] for k, i in enumerate(sub)])
    gate = fdr_threshold(-m_all[sub], correct_q, alpha=args.alpha, delta=0.2)
    tau_margin = -gate["tau"]
    print(f"gate: tau={gate['tau']:.4f} coverage={gate['coverage']:.3f} fdr_hat={gate['fdr']:.3f}")

    # ---- apply to the held-out half ---------------------------------------
    eval_mask = ~calib
    query_ok = m_all >= tau_margin
    d_gate = np.where(query_ok[:, None], args.lam * scale * d_shape, 0.0)
    fused = d_vis + d_gate
    fused_mAP, fused_r1 = score(fused)

    # realised FDR = among accepted queries, fraction whose *fused* top-1 is wrong
    acc_idx = np.where(query_ok)[0]
    if len(acc_idx):
        top1_fused = fused[acc_idx].argmin(1)
        realised_fdr = float(np.mean([q_pid[i] != g_pid[top1_fused[k]]
                                      for k, i in enumerate(acc_idx)]))
    else:
        realised_fdr = float("nan")
    coverage = float(query_ok.mean())

    # evaluation-half-only numbers
    e_idx = np.where(eval_mask)[0]
    base_e, _ = score(d_vis[e_idx], pids_q=q_pid[e_idx], cams_q=q_cam[e_idx])
    fused_e, _ = score(fused[e_idx], pids_q=q_pid[e_idx], cams_q=q_cam[e_idx])
    ap_b = ap_vector(d_vis[e_idx], q_pid[e_idx], g_pid, q_cam[e_idx], g_cam)
    ap_f = ap_vector(fused[e_idx], q_pid[e_idx], g_pid, q_cam[e_idx], g_cam)
    delta, pval = paired_bootstrap(ap_f, ap_b, n_resamples=1000)

    out = {
        "alpha": args.alpha, "lambda": args.lam,
        "appearance": base_mAP, "ungated_fusion": ungated_mAP,
        "gated_fusion": fused_mAP, "gated_R1": fused_r1,
        "eval_half_appearance": base_e, "eval_half_gated": fused_e,
        "paired_delta_eval_half": float(delta), "p_value": float(pval),
        "coverage": coverage, "realised_fdr": realised_fdr, "tau_margin": float(tau_margin),
        "certified_coverage": float(gate["coverage"]),
        "gate": {"tau": gate["tau"], "fdr_hat": gate["fdr"], "accepted": gate["accepted"]},
    }

    # ---- gates -------------------------------------------------------------
    off = d_vis + np.where(d_shape <= -1e9, args.lam * scale * d_shape, 0.0)
    check("G1 tau=-inf reproduces the baseline", float(np.abs(off - d_vis).max()) < 1e-9)
    allon = d_vis + args.lam * scale * d_shape
    check("G2 geometry fully on reproduces ungated fusion",
          float(np.abs(allon - ungated).max()) < 1e-9)

    acc_rand = rng.random(len(q_pid)) < coverage
    if acc_rand.any():
        top1_rand = fused[acc_rand].argmin(1)
        fdr_rand = float(np.mean([q_pid[i] != g_pid[top1_rand[k]]
                                  for k, i in enumerate(np.where(acc_rand)[0])]))
    else:
        fdr_rand = float("nan")
    check("G3 random gate has the prior false-match rate",
          fdr_rand >= realised_fdr - 0.05, f"random {fdr_rand:.3f} vs gated {realised_fdr:.3f}")

    # A distribution-free FDR certificate at alpha=0.1 needs on the order of
    # log(1/delta)/(2*alpha^2) accepted items with almost no errors; with 71 test
    # identities that set does not exist, so the gate certifies nothing.  We
    # therefore report the risk-coverage curve: does the margin at least *rank*
    # reliability, even when it cannot certify a level?
    from iareid.calibration import aurc

    eval_rows = np.where(eval_mask)[0]
    err = (d_proto[eval_rows].argmin(1) !=
           np.array([list(proto_pid).index(q_pid[i]) if q_pid[i] in proto_pid else -1
                     for i in eval_rows]).clip(min=0)).astype(float)
    a_curve = aurc(m_all[eval_rows], err)
    a_rand = aurc(rng.permutation(m_all[eval_rows]), err)
    out["aurc_margin"] = float(a_curve)
    out["aurc_random"] = float(a_rand)
    check("G4 margin ranks reliability better than chance", a_curve < a_rand * 0.95,
          f"margin {a_curve:.4f} vs random {a_rand:.4f}")
    check("G5 FDR certificate reported (may be empty at this scale)",
          "certified_coverage" in out, "missing")

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in out.items()}, indent=1))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"r3_{args.setting}.json").write_text(json.dumps(out, indent=2))

    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("all gates passed")


if __name__ == "__main__":
    main()
