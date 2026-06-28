#!/usr/bin/env python3
import argparse
import glob
import os

import numpy as np
from scipy.spatial import cKDTree


def find(base, fname):
    out = {}
    for path in sorted(glob.glob(os.path.join(base, "**", fname), recursive=True)):
        parts = os.path.dirname(path).replace("\\", "/").split("/")
        key = "/".join(parts[parts.index("shapenet"):]) if "shapenet" in parts else os.path.relpath(os.path.dirname(path), base)
        out[key] = path
    return out


def norm(pc):
    c = (pc.max(0) + pc.min(0)) / 2.0
    pc = pc - c
    s = np.sqrt((pc ** 2).sum(1)).max()
    return (pc if s < 1e-12 else pc / s), c, s


def score_to(pred, noisy):
    if noisy < 1e-15:
        return 100.0 if pred < 1e-15 else 0.0
    return max(0.0, min(100.0, 100.0 * (1.0 - pred / noisy)))


def eval_label(label, pred_map, cleans, noisys):
    keys = sorted(set(cleans) & set(noisys) & set(pred_map))
    vals = {k: [] for k in ["local", "cd", "p2s", "prec", "cover"]}
    for key in keys:
        clean = np.load(cleans[key]).astype(np.float64)
        noisy = np.load(noisys[key]).astype(np.float64)
        pred = np.load(pred_map[key]).astype(np.float64)
        cn, c, s = norm(clean)
        nn = (noisy - c) / s
        pn = (pred - c) / s
        ctree = cKDTree(cn)
        ntree = cKDTree(nn)
        ptree = cKDTree(pn)
        noisy_p2s = (ctree.query(nn)[0] ** 2).mean()
        noisy_cov = (ntree.query(cn)[0] ** 2).mean()
        pred_p2s = (ctree.query(pn)[0] ** 2).mean()
        pred_cov = (ptree.query(cn)[0] ** 2).mean()
        cd = score_to(pred_p2s + pred_cov, noisy_p2s + noisy_cov)
        p2s = score_to(pred_p2s, noisy_p2s)
        cover = score_to(pred_cov, noisy_cov)
        vals["cd"].append(cd)
        vals["p2s"].append(p2s)
        vals["prec"].append(p2s)
        vals["cover"].append(cover)
        vals["local"].append(0.5 * cd + 0.5 * p2s)
    return {k: float(np.mean(v)) for k, v in vals.items()}, len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--val-dir", default="./dataset_local_val_testlike")
    args = ap.parse_args()

    cleans = find(args.val_dir, "clean.npy")
    noisys = find(args.val_dir, "noisy.npy")
    labels = [x.strip() for x in args.labels.replace(",", " ").split() if x.strip()]
    print(f"{'label':90s} {'n':>4s} {'LOCAL':>7s} {'CD':>7s} {'P2S':>7s} {'prec':>7s} {'cover':>7s}")
    for label in labels:
        pred = find(os.path.join(args.outputs_root, label), "denoised.npy")
        m, n = eval_label(label, pred, cleans, noisys)
        print(f"{label:90s} {n:4d} {m['local']:7.2f} {m['cd']:7.2f} {m['p2s']:7.2f} {m['prec']:7.2f} {m['cover']:7.2f}")


if __name__ == "__main__":
    main()
