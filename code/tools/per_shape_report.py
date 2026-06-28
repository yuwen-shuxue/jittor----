#!/usr/bin/env python3
"""
Per-shape diagnosis of the ensemble output on local val (CPU-only; safe while training runs).

The aggregate LOCAL number hides three things this prints:
  1) Whether the CD deficit is uniform across shapes or carried by a few heavy shapes.
     The real board also reports pooled means (mean_CD_pred etc.); both aggregations are
     printed so we can compare our val structure against the board's diagnostics.
  2) Whether bad coverage is CLUMPING (pred self-NN spacing << clean spacing) or shrinkage.
  3) An oracle upper bound for per-shape blend factors gamma (global gamma=1 was optimal;
     if the oracle gains little, per-shape adaptive blending is dead too).

usage:
  python tools/per_shape_report.py --outputs-root <EXP>/infer/val \
      --labels "m6__s3_hard__ema_299 m5__s3_hard__ema_299 m9__s3_in2__ema_299" \
      --val-dir ./dataset_local_val_testlike
"""
import argparse, glob, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

def find(base, fname):
    out = {}
    for p in sorted(glob.glob(os.path.join(base, "**", fname), recursive=True)):
        parts = os.path.dirname(p).replace("\\", "/").split("/")
        key = "/".join(parts[parts.index("shapenet"):]) if "shapenet" in parts else os.path.relpath(os.path.dirname(p), base)
        out[key] = p
    return out

def norm(pc):
    c = (pc.max(0) + pc.min(0)) / 2.0; pc = pc - c
    s = np.sqrt((pc ** 2).sum(1)).max()
    return (pc if s < 1e-12 else pc / s), c, s

def score_to(pred, noisy):
    return 100.0 if noisy < 1e-15 and pred < 1e-15 else (0.0 if noisy < 1e-15 else max(0.0, min(100.0, 100.0*(1.0-pred/noisy))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--val-dir", default="./dataset_local_val_testlike")
    ap.add_argument("--class-filter", default=None, help="optional ShapeNet class id, e.g. 04379243")
    ap.add_argument("--gammas", nargs="+", type=float, default=[0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1])
    args = ap.parse_args()

    labs = args.labels.split()
    per = {lab: find(os.path.join(args.outputs_root, lab), "denoised.npy") for lab in labs}
    cleans, noisys = find(args.val_dir, "clean.npy"), find(args.val_dir, "noisy.npy")
    keys = sorted(set(cleans) & set(noisys) & set.intersection(*[set(p) for p in per.values()]))
    if args.class_filter:
        keys = [k for k in keys if f"/{args.class_filter}/" in f"/{k}/"]
    print(f"[per-shape] {len(labs)} labels, {len(keys)} shapes, gamma grid {args.gammas}")

    rows = []
    for k in keys:
        clean = np.load(cleans[k]).astype(np.float64); noisy = np.load(noisys[k]).astype(np.float64)
        pred = np.mean([np.load(per[lab][k]).astype(np.float64) for lab in labs], 0)
        cn, c, s = norm(clean); ctree = cKDTree(cn)
        nn, an = (noisy - c) / s, (pred - c) / s
        # squared-distance halves in normalized space; raw values = normalized * s^2
        da_n = (ctree.query(nn)[0] ** 2).mean(); db_n = (cKDTree(nn).query(cn)[0] ** 2).mean()
        atree = cKDTree(an)
        da_a = (ctree.query(an)[0] ** 2).mean(); db_a = (atree.query(cn)[0] ** 2).mean()
        # spacing: median self-NN distance (k=2 -> 2nd hit), normalized space
        sp_clean = float(np.median(ctree.query(cn, k=2)[0][:, 1]))
        sp_pred = float(np.median(atree.query(an, k=2)[0][:, 1]))
        # per-shape oracle gamma: maximize 0.5*CDscore + 0.5*P2Sscore for this shape
        disp = an - nn
        best_g, best_L = 1.0, None
        for g in args.gammas:
            gn = nn + g * disp
            ga = (ctree.query(gn)[0] ** 2).mean(); gb = (cKDTree(gn).query(cn)[0] ** 2).mean()
            L = 0.5 * score_to(ga + gb, da_n + db_n) + 0.5 * score_to(ga, da_n)
            if best_L is None or L > best_L + 1e-9: best_g, best_L = g, L
        rows.append(dict(
            key=k, s=s,
            cd_sc=score_to(da_a + db_a, da_n + db_n), p2s_sc=score_to(da_a, da_n),
            prec=score_to(da_a, da_n), cover=score_to(db_a, db_n),
            cd_raw_pred=(da_a + db_a) * s * s, cd_raw_noisy=(da_n + db_n) * s * s,
            p2s_raw_pred=da_a * s * s, p2s_raw_noisy=da_n * s * s,
            clump=sp_pred / max(sp_clean, 1e-12), noise=float(np.sqrt(da_n) * s),
            o_gamma=best_g, o_local=best_L,
        ))

    L = np.array([0.5 * r["cd_sc"] + 0.5 * r["p2s_sc"] for r in rows])
    cd = np.array([r["cd_sc"] for r in rows]); cov = np.array([r["cover"] for r in rows])
    # both aggregations: per-shape average (our LOCAL / likely the board score) vs pooled means
    pcd_p, pcd_n = sum(r["cd_raw_pred"] for r in rows), sum(r["cd_raw_noisy"] for r in rows)
    pp_p, pp_n = sum(r["p2s_raw_pred"] for r in rows), sum(r["p2s_raw_noisy"] for r in rows)
    print(f"\nAGG per-shape-avg : LOCAL={L.mean():.2f} CD={cd.mean():.2f} P2S~={np.mean([r['p2s_sc'] for r in rows]):.2f}"
          f"  prec={np.mean([r['prec'] for r in rows]):.2f} cover={cov.mean():.2f}")
    print(f"AGG pooled (board diag style): CD {100*(1-pcd_p/pcd_n):.2f}  P2S~ {100*(1-pp_p/pp_n):.2f}"
          f"   mean_CD_pred={pcd_p/len(rows):.3e} mean_CD_noisy={pcd_n/len(rows):.3e}")
    q = np.percentile
    print(f"\nCD score quartiles   : min {cd.min():.1f} | p25 {q(cd,25):.1f} | med {q(cd,50):.1f} | p75 {q(cd,75):.1f} | max {cd.max():.1f}   (shapes at 0: {(cd<=0).sum()})")
    print(f"cover score quartiles: min {cov.min():.1f} | p25 {q(cov,25):.1f} | med {q(cov,50):.1f} | p75 {q(cov,75):.1f} | max {cov.max():.1f}   (shapes at 0: {(cov<=0).sum()})")

    share = np.array([r["cd_raw_pred"] for r in rows]); share = share / share.sum() * 100
    order = np.argsort(cd)
    print(f"\nworst shapes by CD score (share% = share of pooled pred CD):")
    print(f"{'shape':36s} {'CDsc':>6s} {'cover':>6s} {'prec':>6s} {'clump':>6s} {'noise':>8s} {'share%':>6s} {'oG':>5s}")
    for i in order[:12]:
        r = rows[i]
        print(f"{r['key'][:36]:36s} {r['cd_sc']:6.1f} {r['cover']:6.1f} {r['prec']:6.1f} {r['clump']:6.2f} {r['noise']:8.5f} {share[i]:6.1f} {r['o_gamma']:5.2f}")

    noise = np.array([r["noise"] for r in rows]); clump = np.array([r["clump"] for r in rows])
    og = np.array([r["o_gamma"] for r in rows]); oL = np.array([r["o_local"] for r in rows])
    print(f"\nspearman: cover~noise {spearmanr(cov, noise)[0]:+.2f}   cover~clump {spearmanr(cov, clump)[0]:+.2f}"
          f"   CDsc~noise {spearmanr(cd, noise)[0]:+.2f}   oracle_gamma~noise {spearmanr(og, noise)[0]:+.2f}")
    print(f"clump ratio (pred spacing / clean spacing): med {np.median(clump):.2f}  p25 {q(clump,25):.2f}  p75 {q(clump,75):.2f}  (<1 = clumping)")
    print(f"\nORACLE per-shape gamma: LOCAL {L.mean():.2f} -> {oL.mean():.2f} (+{oL.mean()-L.mean():.2f})"
          f"   chosen gammas: {dict(zip(*np.unique(og, return_counts=True)))}")
    print("(oracle uses the answer key; treat the gain as an UPPER BOUND for any per-shape policy)")

if __name__ == "__main__":
    main()
