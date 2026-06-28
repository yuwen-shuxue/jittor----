#!/usr/bin/env python3
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=50000)
    args = ap.parse_args()

    count = 0
    bad = []
    for dirpath, _, filenames in os.walk(args.root):
        for name in filenames:
            if name != "denoised.npy":
                continue
            path = os.path.join(dirpath, name)
            a = np.load(path)
            count += 1
            if a.shape != (args.n, 3) or a.dtype != np.float32 or not np.isfinite(a).all():
                bad.append((path, a.shape, str(a.dtype), bool(np.isfinite(a).all())))
    if bad:
        for item in bad[:20]:
            print("BAD", item)
        raise SystemExit(f"{len(bad)} bad files out of {count}")
    print(f"[ok] {count} files under {args.root}: shape=({args.n},3), dtype=float32, finite")


if __name__ == "__main__":
    main()
