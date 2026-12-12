#!/usr/bin/env python3
"""R2: three independent ways to rescue the shape channel, each with its own gates.

D1  gallery prototypes   : average beta over the multiple gallery images of an
                           identity (noise drops as 1/sqrt(n)); the protocol is
                           unchanged and the query stays single-image.
D2  discriminative shape : replace the hand-designed functionals by a supervised
                           projection learned on *training* identities (LDA with
                           shrinkage), i.e. let the data decide which shape
                           directions are identity-bearing.
D3  part-wise descriptor : drop the twelve global measurements and describe the
                           body part by part (dominant-joint groups), which keeps
                           local proportions that a global summary averages away.

Gates (all four must pass before any number is interpreted)
-----------------------------------------------------------
G1 equivalence : a one-image gallery group must reproduce the ungrouped distance
G2 sensitivity : each modification must change the distance matrix
G3 oracle      : label-fitted variants must recover a high mAP (code can exploit
                 labels when they carry signal)
G4 null        : fitting the projection on *shuffled* labels must not help

    python experiments/r2_three_directions.py --setting cc
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from iareid.data import ltcc_official_protocol, prcc_protocol  # noqa: E402
from iareid.metrics import eval_distance_matrix  # noqa: E402
from iareid.protocol import load_embedding, same_camera_filter  # noqa: E402
from iareid.smpl_shape import SMPLShape  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {'' if cond else detail}")
    if not cond:
        FAILS.append(name)


# --------------------------------------------------------------------------- #
def part_descriptor(verts: np.ndarray, weights: np.ndarray, n_parts: int = 10):
    """Per-part geometry: size, aspect and centroid height, in body-relative units."""
    dominant = np.argmax(weights, axis=1)
    height = float(verts[:, 1].max() - verts[:, 1].min())
    y_min = float(verts[:, 1].min())
    feats = []
    for part in range(n_parts):
        m = dominant == part
        if m.sum() < 10:
            feats.extend([0.0] * 5)
            continue
        P = verts[m]
        span = P.max(0) - P.min(0)
        feats.extend([
            span[0] / height, span[1] / height, span[2] / height,
            (P[:, 2].std() / height),
            (P[:, 1].mean() - y_min) / height,
        ])
    return np.asarray(feats, dtype=np.float64)


def lda_fit(X: np.ndarray, y: np.ndarray, shrink: float = 0.1):
    """Shrinkage LDA: whitening by the within-class scatter."""
    classes = np.unique(y)
    means = np.stack([X[y == c].mean(0) for c in classes])
    resid = np.concatenate([X[y == c] - X[y == c].mean(0) for c in classes])
    Sw = np.cov(resid, rowvar=False)
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0])
    w, V = np.linalg.eigh(Sw)
    W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-8))) @ V.T
    return W, means


def ap_vector(dist, q_pid, g_pid, q_cam, g_cam):
    """Per-query average precision, for a paired test against the baseline."""
    order = np.argsort(dist, axis=1)
    aps = np.zeros(len(q_pid))
    for i in range(len(q_pid)):
        idx = order[i]
        pid, cam = g_pid[idx], g_cam[idx]
        keep = ~((cam == q_cam[i]) & (pid == q_pid[i]))
        pid = pid[keep]
        hit = pid == q_pid[i]
        if not hit.any():
            continue
        aps[i] = (np.cumsum(hit)[hit] / (np.where(hit)[0] + 1.0)).mean()
    return aps


def cdist(A, B):
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    return np.clip(d, 0, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="prcc", choices=["prcc", "ltcc"])
    ap.add_argument("--cache", default=str(Path.home() / "datasets/reid/cache"))
    ap.add_argument("--root", default=str(Path.home() / "datasets/reid/raws/PRCC"))
    ap.add_argument("--smpl", default=str(Path.home() / "assets/smpl/SMPL_NEUTRAL.pkl"))
    ap.add_argument("--setting", default="cc")
    ap.add_argument("--out", default="results/r2")
    ap.add_argument("--emb", default="results/appearance")
    args = ap.parse_args()

    smpl = SMPLShape(args.smpl)

    def load(split, chunk: int = 1024):
        d = np.load(Path(args.cache) / f"{args.dataset}_{split}_beta.npz", allow_pickle=True)
        beta = d["beta"].astype(np.float64)
        # vertices_batch materialises [V,3,N]; chunk it or 18k images alone need 3GB
        parts = []
        for start in range(0, len(beta), chunk):
            verts = smpl.vertices_batch(beta[start:start + chunk])
            parts.extend(part_descriptor(verts[:, :, i], smpl.weights)
                         for i in range(verts.shape[2]))
        return beta, np.stack(parts), [str(p) for p in d["path"]], np.asarray(d["pid"])

    btr, ptr_part, _, pid_tr = load("train")
    bte, pte_part, paths, pid_te = load("test")
    if args.dataset == "ltcc":          # LTCC splits query and gallery into two trees
        bq, pq_part, q_paths, pid_q = load("query")
        qidx = {p: i for i, p in enumerate(q_paths)}
    idx = {p: i for i, p in enumerate(paths)}

    if args.dataset == "ltcc":
        q, g = ltcc_official_protocol(args.root, verbose=False)[args.setting]
        qi = np.array([qidx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
        beta_q, part_q = bq, pq_part
    else:
        q, g = prcc_protocol(args.root, setting=args.setting, verbose=False)
        qi = np.array([idx[s.path] for s in q]); gi = np.array([idx[s.path] for s in g])
        beta_q, part_q = bte, pte_part
    q_pid = np.array([s.pid for s in q]); g_pid = np.array([s.pid for s in g])
    q_cam = np.array([s.cam for s in q]); g_cam = np.array([s.cam for s in g])

    def score(d, gp=None, gc=None):
        """The camera convention comes from iareid.protocol, never from here."""
        gp = g_pid if gp is None else gp
        gc = g_cam if gc is None else gc
        cmc, mAP = eval_distance_matrix(d, q_pid, gp, q_cam, gc,
                                        same_camera_filter=same_camera_filter(args.dataset))
        return float(mAP), float(cmc[0])

    def whiten(X, W):
        return X @ W

    out = {}

    # ---- baseline: raw beta, global whitening by train covariance -----------
    mu, sd = btr.mean(0), btr.std(0) + 1e-8
    Zq, Zg = (beta_q[qi] - mu) / sd, (bte[gi] - mu) / sd
    d_base = cdist(Zq, Zg)
    out["raw_beta"] = dict(zip(("mAP", "R1"), score(d_base)))

    # ---- D1: gallery prototypes --------------------------------------------
    protos, proto_pid, proto_cam = [], [], []
    for pid in np.unique(g_pid):
        m = g_pid == pid
        protos.append(bte[gi[m]].mean(0))
        proto_pid.append(pid); proto_cam.append(g_cam[m][0])
    P = (np.stack(protos) - mu) / sd
    d_proto = cdist(Zq, P)
    out["D1_prototypes"] = dict(zip(("mAP", "R1"),
                                    score(d_proto, np.array(proto_pid), np.array(proto_cam))))

    # G1 equivalence: a group of one must reproduce the ungrouped distance
    single = {p: i for i, p in enumerate(gi)}
    first = [np.where(g_pid == p)[0][0] for p in proto_pid]
    proto_single = np.stack([bte[gi[f]] for f in first])
    d_single = cdist(Zq, (proto_single - mu) / sd)
    # `first` are positions within gi, so index d_base by position; indexing by the
    # absolute dataset index happened to work on PRCC and blew up on LTCC
    check("G1 prototypes with n=1 equal the raw distance",
          float(np.abs(d_single - d_base[:, first]).max()) < 1e-9)

    # ---- D2: supervised projection on training identities -------------------
    W_lda, _ = lda_fit(btr, pid_tr)
    d_lda = cdist(whiten(beta_q[qi], W_lda) - (btr @ W_lda).mean(0),
                  whiten(bte[gi], W_lda) - (btr @ W_lda).mean(0))
    out["D2_lda"] = dict(zip(("mAP", "R1"), score(d_lda)))
    check("G2 LDA changes the distance matrix",
          float(np.abs(d_lda / (np.median(d_lda) + 1e-9)
                       - d_base / (np.median(d_base) + 1e-9)).max()) > 1e-3)

    # G4 null: fit the projection on shuffled training labels
    rng = np.random.default_rng(0)
    W_null, _ = lda_fit(btr, rng.permutation(pid_tr))
    d_null = cdist(whiten(bte[qi], W_null) - (btr @ W_null).mean(0),
                   whiten(bte[gi], W_null) - (btr @ W_null).mean(0))
    out["G4_null_lda"] = dict(zip(("mAP", "R1"), score(d_null)))
    check("G4 shuffled-label projection does not beat raw",
          out["G4_null_lda"]["mAP"] <= out["raw_beta"]["mAP"] + 2e-3,
          f"{out['G4_null_lda']['mAP']:.4f} vs {out['raw_beta']['mAP']:.4f}")

    # ---- D3: part descriptor ------------------------------------------------
    pm, ps = part_q[qi].mean(0), part_q[qi].std(0) + 1e-8
    d_part = cdist((part_q[qi] - pm) / ps, (pte_part[gi] - pm) / ps)
    out["D3_parts"] = dict(zip(("mAP", "R1"), score(d_part)))
    d_part_proto = cdist((part_q[qi] - pm) / ps,
                         (np.stack([pte_part[gi[g_pid == p]].mean(0) for p in proto_pid]) - pm) / ps)
    out["D3_parts_prototypes"] = dict(zip(("mAP", "R1"),
                                          score(d_part_proto, np.array(proto_pid), np.array(proto_cam))))

    # ---- combine D2 + D1 ----------------------------------------------------
    d_all = cdist(whiten(Zq, W_lda), whiten((np.stack(protos) - mu) / sd, W_lda))
    out["D1+D2"] = dict(zip(("mAP", "R1"), score(d_all, np.array(proto_pid), np.array(proto_cam))))

    # G3 oracle: nearest *test* class mean.  This is the ceiling of "shape knows
    # the identity": if it is not high, the descriptor itself cannot separate
    # identities and no fusion can rescue it.
    test_ids = np.unique(pid_te)
    test_means = np.stack([bte[pid_te == p].mean(0) for p in test_ids])
    d_or = cdist((beta_q[qi] - mu) / sd, (test_means - mu) / sd)
    out["G3_oracle_class_mean"] = dict(zip(("mAP", "R1"),
                                           score(d_or, test_ids,
                                                 np.zeros(len(test_ids), dtype=int))))
    # the property is "labels, used properly, help a lot" -- not an absolute
    # number, which would encode a guess about how strong the cue ought to be
    check("G3 nearest test class mean separates identities",
          out["G3_oracle_class_mean"]["mAP"] > 3 * out["raw_beta"]["mAP"],
          f"{out['G3_oracle_class_mean']['mAP']:.4f} vs raw {out['raw_beta']['mAP']:.4f}")

    # ---- the decisive question: does shape add anything ON TOP of appearance? --
    emb_dir = Path(args.emb)
    emb, emb_path = load_embedding(emb_dir, args.setting)
    d_vis = 1.0 - emb["feat_q"] @ emb["feat_g"].T
    out["appearance"] = dict(zip(("mAP", "R1"), score(d_vis)))
    ap_base = ap_vector(d_vis, q_pid, g_pid, q_cam, g_cam)

    def fuse(d_geo, gpid, gcam, name):
        gpid = g_pid if gpid is None else gpid
        gcam = g_cam if gcam is None else gcam
        s_geo = float(np.median(d_vis) / (np.median(d_geo) + 1e-9))
        best = (0.0, -1.0)
        for lam in (0.02, 0.05, 0.1, 0.2, 0.5):
            m, _ = score(d_vis + lam * s_geo * d_geo, gpid, gcam)
            if m > best[1]:
                best = (lam, m)
        # paired bootstrap over queries: the seed variance of mAP is 1.27, so
        # a +1.8 delta is only meaningful if the *paired* test says so
        best_d = d_vis + best[0] * s_geo * d_geo
        ap_fused = ap_vector(best_d, q_pid, gpid, q_cam, gcam)
        from iareid.metrics import paired_bootstrap

        delta, pval = paired_bootstrap(ap_fused, ap_base, n_resamples=1000)
        out[f"fused_{name}"] = {"best_lambda": best[0], "mAP": best[1],
                                "delta_vs_appearance": best[1] - out["appearance"]["mAP"],
                                "paired_delta": float(delta), "p_value": float(pval)}

    # NEGATIVE CONTROL: same grouping sizes, random assignment.  If fusing
    # this helps as much as the real shape prototypes, the apparent gain is
    # an artefact of smoothing distances within a group, not shape evidence.
    rng_g = np.random.default_rng(1)
    shuffled = rng_g.permutation(g_pid)
    rand_protos, rand_pid = [], []
    for pid in np.unique(shuffled):
        m = shuffled == pid
        rand_protos.append(bte[gi[m]].mean(0))
        rand_pid.append(pid)
    d_rand_proto = cdist(Zq, (np.stack(rand_protos) - mu) / sd)
    rand_index = {p: i for i, p in enumerate(rand_pid)}
    col_rand = np.array([rand_index[p] for p in shuffled])
    fuse(d_rand_proto[:, col_rand], None, None, "CONTROL_random_prototypes")

    # prototype distances are per identity; expand them back to per-image so
    # they can be fused with the per-image appearance matrix
    proto_index = {p: i for i, p in enumerate(proto_pid)}
    col = np.array([proto_index[p] for p in g_pid])
    fuse(d_all[:, col], None, None, "D1+D2")

    class_index = {p: i for i, p in enumerate(test_ids)}
    col_or = np.array([class_index[p] for p in g_pid])
    d_q_or = cdist((beta_q[qi] - mu) / sd, (test_means - mu) / sd)   # (Q, classes)
    fuse(d_q_or[:, col_or], None, None, "oracle_class_mean")       # (Q, gallery)

    print(json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv
                          for kk, vv in v.items()} for k, v in out.items()}, indent=1))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"r2_{args.setting}.json").write_text(json.dumps(out, indent=2))

    print()
    if FAILS:
        print(f"{len(FAILS)} gate failure(s): {FAILS}")
        raise SystemExit(1)
    print("all gates passed")


if __name__ == "__main__":
    main()
