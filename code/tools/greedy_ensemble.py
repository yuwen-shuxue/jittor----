#!/usr/bin/env python3
"""
Greedy ensemble selection over the Phase-1 inference pool, scored with the EXACT local metric
(same CD + P2S-proxy as tools/eval_local_val.py). Averaging decorrelated outputs is the real
ensemble lever; greedy forward-selection finds the subset of (member,policy) outputs that
maximizes val_testlike LOCAL.

mode=select (on val):
  python tools/greedy_ensemble.py --mode select --val-outputs <EXP>/infer/val \
      --val-dir ./dataset_local_val_testlike [--max-size 12]
  -> prints the chosen labels + LOCAL/CD/P2S, plus best-single and all-pool for reference.

mode=build (make the submission from chosen labels' TEST outputs):
  python tools/greedy_ensemble.py --mode build --test-outputs <EXP>/infer/test \
      --labels "m9__s3_hard__299 m5__s2_hard__ema_299 ..." --out-zip <EXP>/submissions/E030_phase1.zip
"""
import argparse, glob, os, sys, zipfile
import numpy as np
from scipy.spatial import cKDTree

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

def labels_in(root):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))

# ---------------- select mode ----------------
def select(args):
    val = args.val_dir
    cleans, noisys = find(val, "clean.npy"), find(val, "noisy.npy")
    target_count = len(cleans)
    raw_pool = labels_in(args.val_outputs)
    pool = []
    preds = {}
    sizes = {}
    for lab in raw_pool:
        pred = find(os.path.join(args.val_outputs, lab), "denoised.npy")
        if len(pred) != target_count:
            print(f"  skip {lab} (pred_count={len(pred)} != {target_count})")
            continue
        sample = np.load(next(iter(pred.values())))
        sizes[lab] = int(sample.shape[0])
        pool.append(lab)
        preds[lab] = pred
    if not pool:
        raise SystemExit("[select] no complete labels found")
    # Keep only labels with the dominant point count so index-wise averaging is valid.
    # This excludes smoke/probe labels and mixed-count outputs like 100k expand variants.
    size_hist = {}
    for lab in pool:
        size_hist[sizes[lab]] = size_hist.get(sizes[lab], 0) + 1
    target_size = max(size_hist.items(), key=lambda x: (x[1], -x[0]))[0]
    if len(size_hist) > 1:
        print(f"  size histogram: {dict(sorted(size_hist.items()))}; target_size={target_size}")
    keep = [lab for lab in pool if sizes[lab] == target_size]
    drop = [lab for lab in pool if sizes[lab] != target_size]
    for lab in drop:
        print(f"  skip {lab} (pred_shape={sizes[lab]} != target_size={target_size})")
        preds.pop(lab, None)
    pool = keep
    keys = sorted(set(cleans) & set(noisys) & set.intersection(*[set(p) for p in preds.values()]))
    print(f"[select] pool={len(pool)} complete labels  keys={len(keys)}")
    # precompute per-shape: normalized clean, tree, center/scale, cd_noisy, p2s_noisy
    P = {}
    for k in keys:
        clean = np.load(cleans[k]).astype(np.float64); noisy = np.load(noisys[k]).astype(np.float64)
        cn, c, s = norm(clean); tree = cKDTree(cn)
        nn = (noisy - c) / s
        da = (tree.query(nn)[0] ** 2).mean(); db = (cKDTree(nn).query(cn)[0] ** 2).mean()
        P[k] = dict(cn=cn, tree=tree, c=c, s=s, cd_noisy=da+db, p2s_noisy=da)
    # load all preds into RAM (float32): lab -> (nkeys,N,3)
    A = {lab: np.stack([np.load(preds[lab][k]).astype(np.float32) for k in keys], 0) for lab in pool}
    def score_set(labs, idxs=None):
        cds, p2s = [], []
        for i in (range(len(keys)) if idxs is None else idxs):
            k = keys[i]
            avg = np.mean([A[l][i] for l in labs], 0).astype(np.float64)
            an = (avg - P[k]["c"]) / P[k]["s"]
            da = (P[k]["tree"].query(an)[0] ** 2).mean()
            db = (cKDTree(an).query(P[k]["cn"])[0] ** 2).mean()
            cds.append(score_to(da+db, P[k]["cd_noisy"])); p2s.append(score_to(da, P[k]["p2s_noisy"]))
        mcd, mp = float(np.mean(cds)), float(np.mean(p2s)); return 0.5*mcd+0.5*mp, mcd, mp
    # --holdout guards against selection overfitting: greedy selects on the even-index half of
    # val_testlike, then is judged on the untouched odd half (keys sorted -> split keeps category mix).
    sel_idx = list(range(0, len(keys), 2)) if args.holdout else None
    hold_idx = list(range(1, len(keys), 2)) if args.holdout else None
    singles = {lab: score_set([lab], sel_idx) for lab in pool}
    for lab, (L, cd, p) in sorted(singles.items(), key=lambda x: -x[1][0]):
        print(f"  single {lab:32s} LOCAL={L:6.2f} CD={cd:6.2f} P2S~={p:6.2f}")
    allL = score_set(pool, sel_idx); print(f"  ALL-POOL avg ({len(pool)}) LOCAL={allL[0]:.2f} CD={allL[1]:.2f} P2S~={allL[2]:.2f}")
    chosen, best = [], (-1, 0, 0)
    while len(chosen) < args.max_size:
        cand = [(score_set(chosen+[l], sel_idx)[0], l) for l in pool if l not in chosen]
        cand.sort(reverse=True)
        if not cand or cand[0][0] <= best[0] + 1e-4: break
        chosen.append(cand[0][1]); best = score_set(chosen, sel_idx)
        print(f"  + {chosen[-1]:32s} -> LOCAL={best[0]:6.2f} CD={best[1]:6.2f} P2S~={best[2]:6.2f}  (size {len(chosen)})")
    print("\n=== GREEDY BEST ===")
    print(f"LOCAL={best[0]:.2f} CD={best[1]:.2f} P2S~={best[2]:.2f}   ({len(chosen)} members)" + ("  [selection half]" if args.holdout else ""))
    print("LABELS: " + " ".join(chosen))
    if args.holdout:
        hb = score_set(chosen, hold_idx)
        hs = max((score_set([l], hold_idx)[0], l) for l in pool)
        print(f"HOLDOUT: chosen-set LOCAL={hb[0]:.2f} CD={hb[1]:.2f} P2S~={hb[2]:.2f}  vs best single on holdout = {hs[1]} LOCAL={hs[0]:.2f}")
        print("(trust the ensemble only if chosen-set also beats the best single on the holdout half)")

# ---------------- build mode ----------------
def build(args):
    labs = args.labels.split()
    per = {lab: find(os.path.join(args.test_outputs, lab), "denoised.npy") for lab in labs}
    keys = sorted(set.intersection(*[set(p) for p in per.values()]))
    print(f"[build] {len(labs)} labels, {len(keys)} shapes")
    out_root = os.path.join(os.path.dirname(args.out_zip), "_phase1_merge")
    bad = 0
    for k in keys:
        avg = np.mean([np.load(per[lab][k]).astype(np.float32) for lab in labs], 0).astype(np.float32)
        if avg.shape != (50000, 3) or not np.isfinite(avg).all(): bad += 1; print("BAD", k, avg.shape); continue
        dst = os.path.join(out_root, k, "denoised.npy"); os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.save(dst, avg)
    n = len(find(out_root, "denoised.npy"))
    assert n == 200 and bad == 0, f"incomplete: n={n} bad={bad}"
    with zipfile.ZipFile(args.out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for k in keys: z.write(os.path.join(out_root, k, "denoised.npy"), os.path.join(k, "denoised.npy"))
    print(f"wrote {args.out_zip}  ({n} shapes)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["select", "build"], required=True)
    ap.add_argument("--val-outputs"); ap.add_argument("--val-dir", default="./dataset_local_val_testlike")
    ap.add_argument("--max-size", type=int, default=12)
    ap.add_argument("--holdout", action="store_true", help="select on half of val, judge on the other half")
    ap.add_argument("--test-outputs"); ap.add_argument("--labels"); ap.add_argument("--out-zip")
    args = ap.parse_args()
    if args.mode == "select": select(args)
    else: build(args)

if __name__ == "__main__":
    main()
