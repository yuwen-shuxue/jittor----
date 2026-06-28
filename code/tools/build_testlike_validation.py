#!/usr/bin/env python
"""Build a test-like validation set from training meshes.

The goal is to create a synthetic validation set whose class mix and coarse
geometry statistics resemble the public test noisy set, so we can compare
historical checkpoints locally and look for score ranking consistency.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from src.data.utils import sample_vertex_groups


FEATURE_COLUMNS = [
    "mean_norm",
    "bbox_max",
    "coord_abs_max",
    "radius_q99",
    "nn1_q50",
    "nn1_q95",
    "nn8_q95",
]

FEATURE_WEIGHT_PROFILES = {
    "balanced": {
        "mean_norm": 1.0,
        "bbox_max": 1.0,
        "coord_abs_max": 1.0,
        "radius_q99": 1.0,
        "nn1_q50": 1.0,
        "nn1_q95": 1.0,
        "nn8_q95": 1.0,
    },
    "density_first": {
        "mean_norm": 0.25,
        "bbox_max": 0.75,
        "coord_abs_max": 0.50,
        "radius_q99": 1.00,
        "nn1_q50": 3.00,
        "nn1_q95": 6.00,
        "nn8_q95": 6.00,
    },
}


def normalize_to_unit_sphere(pc: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    center = (pc.max(axis=0) + pc.min(axis=0)) / 2.0
    centered = pc - center
    scale = float(np.sqrt((centered ** 2).sum(axis=1)).max())
    if scale < 1e-12:
        return centered.astype(np.float32), center.astype(np.float32), scale
    return (centered / scale).astype(np.float32), center.astype(np.float32), scale


def stable_seed(text: str, base_seed: int) -> int:
    digest = hashlib.sha1(text.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "little") ^ base_seed) % (2**32)


def load_mesh(mesh_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load(str(mesh_path), process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    return vertices, faces


def sample_surface_rng(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    tri_0 = vertices[faces[:, 0]]
    tri_1 = vertices[faces[:, 1]]
    tri_2 = vertices[faces[:, 2]]
    face_weights = np.linalg.norm(np.cross(tri_1 - tri_0, tri_2 - tri_0), axis=-1)
    weight_cum = np.cumsum(face_weights, axis=0)
    face_pick = rng.random(num_samples) * weight_cum[-1]
    face_index = np.searchsorted(weight_cum, face_pick)

    tri_origins = tri_0[face_index]
    tri_vectors = np.stack([tri_1[face_index] - tri_origins, tri_2[face_index] - tri_origins], axis=1)
    random_lengths = rng.random((num_samples, 2, 1)).astype(np.float32)
    random_test = random_lengths.sum(axis=1).reshape(-1) > 1.0
    random_lengths[random_test] -= 1.0
    random_lengths = np.abs(random_lengths)
    sample_vector = (tri_vectors * random_lengths).sum(axis=1)
    return (sample_vector + tri_origins).astype(np.float32)


def compute_pc_stats(pc: np.ndarray) -> Dict[str, float]:
    pc = pc.astype(np.float32)
    center = (pc.max(axis=0) + pc.min(axis=0)) / 2.0
    centered = pc - center
    radius = np.sqrt((pc ** 2).sum(axis=1))
    centered_radius = np.sqrt((centered ** 2).sum(axis=1))
    tree = cKDTree(pc)
    dists, _ = tree.query(pc, k=9)
    nn1 = dists[:, 1]
    nn8 = dists[:, 8]
    bbox = pc.max(axis=0) - pc.min(axis=0)
    return {
        "mean_norm": float(np.linalg.norm(pc.mean(axis=0))),
        "bbox_x": float(bbox[0]),
        "bbox_y": float(bbox[1]),
        "bbox_z": float(bbox[2]),
        "bbox_max": float(bbox.max()),
        "coord_abs_max": float(np.abs(pc).max()),
        "radius_q50": float(np.quantile(radius, 0.5)),
        "radius_q95": float(np.quantile(radius, 0.95)),
        "radius_q99": float(np.quantile(radius, 0.99)),
        "radius_max": float(radius.max()),
        "centered_radius_q95": float(np.quantile(centered_radius, 0.95)),
        "centered_radius_max": float(centered_radius.max()),
        "nn1_q01": float(np.quantile(nn1, 0.01)),
        "nn1_q05": float(np.quantile(nn1, 0.05)),
        "nn1_q50": float(np.quantile(nn1, 0.50)),
        "nn1_q95": float(np.quantile(nn1, 0.95)),
        "nn1_q99": float(np.quantile(nn1, 0.99)),
        "nn8_q50": float(np.quantile(nn8, 0.50)),
        "nn8_q95": float(np.quantile(nn8, 0.95)),
    }


def compute_train_stat_row(
    mesh_path: str,
    rel_dir: str,
    clean_samples: int,
    noise_std_min: float,
    noise_std_max: float,
    base_seed: int,
) -> Dict[str, str]:
    vertices, faces = load_mesh(Path(mesh_path))
    seed = stable_seed(rel_dir, base_seed)
    np.random.seed(seed)
    vertex_samples = max(1, clean_samples // 32)
    sampled_vertices, _, _, _ = sample_vertex_groups(
        vertices=vertices,
        faces=faces,
        num_samples=clean_samples,
        num_vertex_samples=vertex_samples,
    )
    pc_clean = normalize_to_unit_sphere(sampled_vertices)[0]
    noise_rng = np.random.default_rng(seed + 17)
    std_rng = np.random.default_rng(seed + 31)
    noise_std = float(std_rng.uniform(noise_std_min, noise_std_max))
    noise = noise_rng.laplace(0.0, noise_std, size=pc_clean.shape).astype(np.float32)
    pc_noisy = (pc_clean + noise).astype(np.float32)

    stats = compute_pc_stats(pc_noisy)
    cls = rel_dir.split("/")[1]
    row = {
        "path": rel_dir,
        "cls": cls,
        "mesh_path": mesh_path,
        "noise_std": f"{noise_std:.8f}",
    }
    for k, v in stats.items():
        row[k] = f"{v:.12f}"
    return row


def build_candidate_list(train_root: Path, classes: Sequence[str]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for cls in sorted(classes):
        cls_root = train_root / "shapenet" / cls
        if not cls_root.exists():
            continue
        for shape_dir in sorted(cls_root.iterdir()):
            mesh_path = shape_dir / "models" / "model_normalized.obj"
            if mesh_path.exists():
                rel_dir = f"shapenet/{cls}/{shape_dir.name}"
                out.append((rel_dir, str(mesh_path)))
    return out


def sample_candidate_pool(
    candidates: List[Tuple[str, str]],
    per_class_cap: int,
    base_seed: int,
) -> List[Tuple[str, str]]:
    if per_class_cap <= 0:
        return candidates
    grouped: Dict[str, List[Tuple[str, str]]] = {}
    for rel_dir, mesh_path in candidates:
        cls = rel_dir.split("/")[1]
        grouped.setdefault(cls, []).append((rel_dir, mesh_path))
    pooled: List[Tuple[str, str]] = []
    for cls in sorted(grouped.keys()):
        cls_candidates = grouped[cls]
        if len(cls_candidates) <= per_class_cap:
            pooled.extend(cls_candidates)
            continue
        seed = stable_seed(cls, base_seed)
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(cls_candidates), size=per_class_cap, replace=False)
        pooled.extend([cls_candidates[i] for i in sorted(indices.tolist())])
    return sorted(pooled)


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def write_csv_rows(path: Path, rows: List[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def row_vec(row: Dict[str, str], cols: Sequence[str]) -> np.ndarray:
    return np.array([float(row[c]) for c in cols], dtype=np.float64)


def get_feature_weights(profile: str, feature_cols: Sequence[str]) -> np.ndarray:
    if profile not in FEATURE_WEIGHT_PROFILES:
        names = ", ".join(sorted(FEATURE_WEIGHT_PROFILES.keys()))
        raise ValueError(f"unknown match_profile={profile!r}, choose one of: {names}")
    weights = FEATURE_WEIGHT_PROFILES[profile]
    return np.array([float(weights.get(c, 1.0)) for c in feature_cols], dtype=np.float64)


def select_matches(
    test_rows: List[Dict[str, str]],
    train_rows: List[Dict[str, str]],
    feature_cols: Sequence[str],
    feature_weights: np.ndarray | None = None,
    match_profile: str = "balanced",
) -> List[Dict[str, str]]:
    test_by_cls: Dict[str, List[Dict[str, str]]] = {}
    train_by_cls: Dict[str, List[Dict[str, str]]] = {}
    for row in test_rows:
        test_by_cls.setdefault(row["cls"], []).append(row)
    for row in train_rows:
        train_by_cls.setdefault(row["cls"], []).append(row)

    global_mean = np.array([np.mean([float(r[c]) for r in test_rows]) for c in feature_cols], dtype=np.float64)
    global_std = np.array([np.std([float(r[c]) for r in test_rows]) + 1e-8 for c in feature_cols], dtype=np.float64)
    if feature_weights is None:
        feature_weights = np.ones(len(feature_cols), dtype=np.float64)

    selected: List[Dict[str, str]] = []
    for cls in sorted(test_by_cls.keys()):
        cls_test = test_by_cls[cls]
        cls_train = train_by_cls.get(cls, [])
        if not cls_train:
            continue

        cls_test_vec = np.stack([(row_vec(r, feature_cols) - global_mean) / global_std for r in cls_test], axis=0)
        cls_train_vec = np.stack([(row_vec(r, feature_cols) - global_mean) / global_std for r in cls_train], axis=0)

        if match_profile == "density_first":
            test_order = sorted(
                range(len(cls_test)),
                key=lambda i: (
                    float(cls_test[i]["nn8_q95"]),
                    float(cls_test[i]["nn1_q95"]),
                    float(cls_test[i]["nn1_q50"]),
                    float(cls_test[i]["radius_q99"]),
                ),
                reverse=True,
            )
        else:
            test_order = sorted(
                range(len(cls_test)),
                key=lambda i: (
                    float(cls_test[i]["nn1_q95"]),
                    float(cls_test[i]["bbox_max"]),
                    float(cls_test[i]["radius_q99"]),
                ),
                reverse=True,
            )

        unused = np.ones(len(cls_train), dtype=bool)
        for test_idx in test_order:
            vec = cls_test_vec[test_idx]
            cand_idx = np.where(unused)[0]
            if len(cand_idx) == 0:
                cand_idx = np.arange(len(cls_train))
            cand_vec = cls_train_vec[cand_idx]
            dist = np.sum(feature_weights[None, :] * (cand_vec - vec) ** 2.0, axis=1)
            best_local = int(np.argmin(dist))
            best_idx = int(cand_idx[best_local])
            unused[best_idx] = False

            test_row = cls_test[test_idx]
            train_row = cls_train[best_idx]
            selected.append(
                {
                    "cls": cls,
                    "test_path": test_row["path"],
                    "train_path": train_row["path"],
                    "train_mesh_path": train_row["mesh_path"],
                    "match_distance": f"{float(np.sqrt(dist[best_local])):.8f}",
                }
            )

    return selected


def build_validation_sample(
    item: Dict[str, str],
    output_root: Path,
    clean_samples: int,
    surface_samples: int,
    noise_std_min: float,
    noise_std_max: float,
    base_seed: int,
) -> Dict[str, str]:
    rel_dir = item["train_path"]
    mesh_path = Path(item["train_mesh_path"])
    vertices, faces = load_mesh(mesh_path)
    seed = stable_seed(rel_dir, base_seed)
    np.random.seed(seed)
    vertex_samples = max(1, clean_samples // 32)
    sampled_vertices, _, _, _ = sample_vertex_groups(
        vertices=vertices,
        faces=faces,
        num_samples=clean_samples,
        num_vertex_samples=vertex_samples,
    )
    pc_clean, center, scale = normalize_to_unit_sphere(sampled_vertices)

    noise_rng = np.random.default_rng(seed + 17)
    std_rng = np.random.default_rng(seed + 31)
    noise_std = float(std_rng.uniform(noise_std_min, noise_std_max))
    noise = noise_rng.laplace(0.0, noise_std, size=pc_clean.shape).astype(np.float32)
    pc_noisy = (pc_clean + noise).astype(np.float32)

    surf_rng = np.random.default_rng(seed + 53)
    surface = sample_surface_rng(vertices, faces, surface_samples, surf_rng)
    surface = ((surface - center) / scale).astype(np.float32) if scale >= 1e-12 else surface.astype(np.float32)

    out_dir = output_root / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "clean.npy", pc_clean.astype(np.float32))
    np.save(out_dir / "noisy.npy", pc_noisy.astype(np.float32))
    np.save(out_dir / "surface.npy", surface.astype(np.float32))

    meta = {
        "rel_dir": rel_dir,
        "cls": item["cls"],
        "source_test_path": item["test_path"],
        "source_train_path": item["train_path"],
        "noise_std": noise_std,
        "match_distance": float(item["match_distance"]),
        "clean_samples": clean_samples,
        "surface_samples": surface_samples,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


def generate_validation_samples(
    selected: List[Dict[str, str]],
    output_root: Path,
    clean_samples: int,
    surface_samples: int,
    noise_std_min: float,
    noise_std_max: float,
    base_seed: int,
    workers: int,
) -> List[Dict[str, str]]:
    output_root.mkdir(parents=True, exist_ok=True)

    if workers and workers > 1:
        results: List[Dict[str, str]] = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    build_validation_sample,
                    item,
                    output_root,
                    clean_samples,
                    surface_samples,
                    noise_std_min,
                    noise_std_max,
                    base_seed,
                )
                for item in selected
            ]
            for fut in as_completed(futures):
                results.append(fut.result())
        return results

    return [
        build_validation_sample(
            item,
            output_root,
            clean_samples,
            surface_samples,
            noise_std_min,
            noise_std_max,
            base_seed,
        )
        for item in selected
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_root", type=str, default="./dataset_train")
    parser.add_argument("--test_stats", type=str, default="../experiment_runs/analysis_test_noisy_20260523/test_noisy_shape_stats.csv")
    parser.add_argument("--output_root", type=str, default="./dataset_val_testlike")
    parser.add_argument("--datalist", type=str, default="./datalist/val_testlike.txt")
    parser.add_argument("--stats_cache", type=str, default="../experiment_runs/VAL001_20260525_testlike_validation/cache/train_noisy_stats.csv")
    parser.add_argument("--selected_csv", type=str, default="../experiment_runs/VAL001_20260525_testlike_validation/cache/selected_matches.csv")
    parser.add_argument("--clean_samples", type=int, default=50000)
    parser.add_argument("--surface_samples", type=int, default=100000)
    parser.add_argument("--stats_samples", type=int, default=1024)
    parser.add_argument("--noise_std_min", type=float, default=0.005)
    parser.add_argument("--noise_std_max", type=float, default=0.020)
    parser.add_argument("--base_seed", type=int, default=20260525)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--candidate_cap_per_class", type=int, default=250)
    parser.add_argument("--max_samples", type=int, default=0, help="limit total selected samples for smoke runs")
    parser.add_argument(
        "--match_profile",
        type=str,
        default="balanced",
        choices=sorted(FEATURE_WEIGHT_PROFILES.keys()),
        help="feature weighting profile used by greedy test-like matching",
    )
    args = parser.parse_args()

    train_root = Path(args.train_root)
    test_rows = load_csv_rows(Path(args.test_stats))
    test_classes = sorted({row["cls"] for row in test_rows})

    stats_cache = Path(args.stats_cache)
    if stats_cache.exists():
        train_rows = load_csv_rows(stats_cache)
    else:
        candidates = build_candidate_list(train_root, test_classes)
        candidates = sample_candidate_pool(candidates, args.candidate_cap_per_class, args.base_seed)
        print(f"candidate pool size: {len(candidates)}", flush=True)
        stats_rows: List[Dict[str, str]] = []
        workers = max(1, args.workers)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = []
            for rel_dir, mesh_path in candidates:
                futures.append(
                    executor.submit(
                        compute_train_stat_row,
                        mesh_path,
                        rel_dir,
                        args.stats_samples,
                        args.noise_std_min,
                        args.noise_std_max,
                        args.base_seed,
                    )
                )
            for fut in as_completed(futures):
                stats_rows.append(fut.result())
                if len(stats_rows) % 50 == 0:
                    print(f"computed stats for {len(stats_rows)}/{len(candidates)} candidates", flush=True)

        stats_rows = sorted(stats_rows, key=lambda r: r["path"])
        stats_cache.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "path",
            "cls",
            "mesh_path",
            "noise_std",
            "mean_norm",
            "bbox_x",
            "bbox_y",
            "bbox_z",
            "bbox_max",
            "coord_abs_max",
            "radius_q50",
            "radius_q95",
            "radius_q99",
            "radius_max",
            "centered_radius_q95",
            "centered_radius_max",
            "nn1_q01",
            "nn1_q05",
            "nn1_q50",
            "nn1_q95",
            "nn1_q99",
            "nn8_q50",
            "nn8_q95",
        ]
        write_csv_rows(stats_cache, stats_rows, fieldnames)
        train_rows = stats_rows

    print(f"selecting matches from {len(train_rows)} candidate rows", flush=True)
    feature_weights = get_feature_weights(args.match_profile, FEATURE_COLUMNS)
    selected = select_matches(
        test_rows,
        train_rows,
        FEATURE_COLUMNS,
        feature_weights=feature_weights,
        match_profile=args.match_profile,
    )
    selected = sorted(
        selected,
        key=lambda r: (r["cls"], r["train_path"]),
    )
    if args.max_samples > 0:
        selected = selected[: args.max_samples]
    print(f"selected {len(selected)} validation items", flush=True)

    selected_csv = Path(args.selected_csv)
    selected_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv_rows(
        selected_csv,
        selected,
        ["cls", "test_path", "train_path", "train_mesh_path", "match_distance"],
    )

    metas = generate_validation_samples(
        selected=selected,
        output_root=Path(args.output_root),
        clean_samples=args.clean_samples,
        surface_samples=args.surface_samples,
        noise_std_min=args.noise_std_min,
        noise_std_max=args.noise_std_max,
        base_seed=args.base_seed,
        workers=args.workers,
    )
    print(f"built {len(metas)} validation samples", flush=True)

    datalist = Path(args.datalist)
    datalist.parent.mkdir(parents=True, exist_ok=True)
    with datalist.open("w") as f:
        for item in selected:
            f.write(f"{item['train_path']}\n")

    summary = {
        "num_selected": len(selected),
        "output_root": str(Path(args.output_root)),
        "datalist": str(datalist),
        "stats_cache": str(stats_cache),
        "selected_csv": str(selected_csv),
        "train_classes": test_classes,
        "match_profile": args.match_profile,
        "noise_std_min": args.noise_std_min,
        "noise_std_max": args.noise_std_max,
        "clean_samples": args.clean_samples,
        "surface_samples": args.surface_samples,
        "stats_samples": args.stats_samples,
        "candidate_cap_per_class": args.candidate_cap_per_class,
        "feature_columns": FEATURE_COLUMNS,
        "feature_weights": {
            col: float(weight)
            for col, weight in zip(FEATURE_COLUMNS, feature_weights.tolist())
        },
    }
    summary_path = selected_csv.parent / "build_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
