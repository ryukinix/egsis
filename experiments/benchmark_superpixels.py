"""Benchmark SLIC vs SLICO vs Compact Watershed vs Felzenszwalb on GrabCut (50 images)."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from loguru import logger

from egsis import metrics
from egsis.datasets import grabcut
from egsis.model import EGSIS


SUPERPIXEL_VARIANTS: List[Dict[str, Any]] = [
    {
        "id": "SP-SLIC",
        "name": "SLIC (n=600, padrão)",
        "params": {
            "superpixel_method": "slic",
            "superpixel_segments": 600,
        },
    },
    {
        "id": "SP-SLICO",
        "name": "SLICO (n=600)",
        "params": {
            "superpixel_method": "slico",
            "superpixel_segments": 600,
        },
    },
    {
        "id": "SP-WS-1",
        "name": "Compact Watershed (c=1e-3)",
        "params": {
            "superpixel_method": "watershed",
            "superpixel_segments": 600,
            "superpixel_watershed_compactness": 0.001,
        },
    },
    {
        "id": "SP-WS-2",
        "name": "Compact Watershed (c=5e-4)",
        "params": {
            "superpixel_method": "watershed",
            "superpixel_segments": 600,
            "superpixel_watershed_compactness": 0.0005,
        },
    },
    {
        "id": "SP-FH-1",
        "name": "Felzenszwalb (s=100, m=50)",
        "params": {
            "superpixel_method": "felzenszwalb",
            "superpixel_felzenszwalb_scale": 100.0,
            "superpixel_felzenszwalb_min_size": 50,
        },
    },
    {
        "id": "SP-FH-2",
        "name": "Felzenszwalb (s=60, m=30)",
        "params": {
            "superpixel_method": "felzenszwalb",
            "superpixel_felzenszwalb_scale": 60.0,
            "superpixel_felzenszwalb_min_size": 30,
        },
    },
]


def compute_oracle_mask(segments: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    flat_s = segments.ravel()
    flat_y = y_true.ravel()
    max_id = int(flat_s.max()) + 1
    counts = np.bincount(flat_s, minlength=max_id)
    fg_counts = np.bincount(flat_s, weights=flat_y, minlength=max_id)
    sp_label = (fg_counts >= (counts / 2.0)).astype(np.uint8)
    return sp_label[segments]


def eval_pair(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "iou": float(metrics.iou(y_true, y_pred)),
        "f1": float(metrics.f1(y_true, y_pred)),
        "precision": float(metrics.precision(y_true, y_pred)),
        "recall": float(metrics.recall(y_true, y_pred)),
        "err": float(metrics.err(y_true, y_pred)),
        "b3_err": float(metrics.boundary_error_rate(y_true, y_pred, band_px=3)),
        "b3_iou": float(metrics.boundary_iou(y_true, y_pred, band_px=3)),
        "b5_err": float(metrics.boundary_error_rate(y_true, y_pred, band_px=5)),
    }


def run_benchmark(
    variants: List[Dict[str, Any]],
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    logger.remove()
    dataset = sorted(grabcut.get_all_dataset(), key=lambda x: x.fname)
    if limit is not None:
        dataset = dataset[:limit]

    results: Dict[str, Any] = {"n_images": len(dataset), "variants": []}

    for var in variants:
        rows = []
        oracle_rows = []
        per_image: Dict[str, Dict[str, float]] = {}

        for item in dataset:
            y_true = item.y_true().astype(np.uint8)
            y_train = item.y_train()

            model = EGSIS(lcu_max_iter=100, **var["params"])

            t0 = time.perf_counter()
            segs = model.build_superpixels(item.data)
            sp_ms = (time.perf_counter() - t0) * 1000.0

            oracle_mask = compute_oracle_mask(segs, y_true)
            oracle_rows.append(eval_pair(y_true, oracle_mask))

            t1 = time.perf_counter()
            model.segments = segs
            model.G = model.build_complex_network(item.data, y_train, segs)
            n_classes = len(np.unique(y_train)) - 1
            from egsis import labeling, lcu as lcu_mod

            cd = lcu_mod.LabeledComponentUnfolding(
                competition_level=model.lcu_competition_level,
                max_iter=model.lcu_max_iter,
                n_classes=n_classes,
                weighted_degree=model.lcu_weighted_degree,
                weighted_vote=model.lcu_weighted_vote,
                balanced_budget=model.lcu_balanced_budget,
                boundary_attenuation=model.lcu_boundary_attenuation,
                vote_affinity_power=model.lcu_vote_affinity_power,
            )
            subs = cd.fit_predict(model.G)
            G_pred = cd.classify_vertexes(subs)
            sp_labels = {node: G_pred.nodes[node]["label"] for node in G_pred.nodes}
            mask_pred = labeling.create_segmentation_mask(segs, sp_labels)
            lcu_ms = (time.perf_counter() - t1) * 1000.0

            y_pred_bin = (mask_pred == 2).astype(np.uint8)
            m = eval_pair(y_true, y_pred_bin)
            m["n_superpixels"] = float(int(segs.max()) + 1)
            m["sp_ms"] = sp_ms
            m["lcu_ms"] = lcu_ms
            m["total_ms"] = sp_ms + lcu_ms
            rows.append(m)
            per_image[item.fname] = m

        def _agg(rs: List[Dict[str, float]]) -> Dict[str, float]:
            return {f"mean_{k}": float(np.mean([r[k] for r in rs])) for k in rs[0]}

        summary = _agg(rows)
        oracle_summary = _agg(oracle_rows)
        results["variants"].append(
            {
                "id": var["id"],
                "name": var["name"],
                "params": var["params"],
                "summary": summary,
                "oracle": oracle_summary,
                "per_image": per_image,
            }
        )
        print(
            f"{var['id']:8s} | {var['name']:26s} | "
            f"SP={summary['mean_n_superpixels']:6.0f} | "
            f"OracB3={oracle_summary['mean_b3_err']*100:5.2f}% | "
            f"IoU={summary['mean_iou']:.4f} | F1={summary['mean_f1']:.4f} | "
            f"B3-ERR={summary['mean_b3_err']*100:5.2f}% | "
            f"sp={summary['mean_sp_ms']:5.0f}ms lcu={summary['mean_lcu_ms']:5.0f}ms tot={summary['mean_total_ms']:5.0f}ms",
            flush=True,
        )

    return results


def format_markdown(results: Dict[str, Any]) -> str:
    lines = [
        "# GrabCut Superpixel Comparison (Option 1 — scikit-image)",
        "",
        f"- **Dataset:** GrabCut (`{results['n_images']}` images, lasso scribbles)",
        "- **EGSIS LCU:** `V6b` defaults (`cielab_grad`, `adaptive_rbf`, `border_contrast`, `balanced_budget`, `boundary_attenuation=1.0`, `lcu_max_iter=100`)",
        "",
        "## Summary Table (Accuracy, Oracle Ceiling & Runtime)",
        "",
        "| ID | Method | Avg SPs | Oracle IoU | Oracle B3-ERR | EGSIS IoU | EGSIS F1 | Global ERR | B3-ERR (3px) | B3-IoU | SP ms | Graph+LCU ms | Total ms |",
        "|----|--------|---------|------------|---------------|-----------|----------|------------|--------------|--------|-------|--------------|----------|",
    ]
    for v in results["variants"]:
        s = v["summary"]
        o = v["oracle"]
        lines.append(
            f"| {v['id']} | {v['name']} | {s['mean_n_superpixels']:.0f} | "
            f"{o['mean_iou']:.4f} | {o['mean_b3_err']*100:.2f}% | "
            f"**{s['mean_iou']:.4f}** | {s['mean_f1']:.4f} | {s['mean_err']*100:.2f}% | "
            f"**{s['mean_b3_err']*100:.2f}%** | {s['mean_b3_iou']:.4f} | "
            f"{s['mean_sp_ms']:.0f} | {s['mean_lcu_ms']:.0f} | {s['mean_total_ms']:.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    res = run_benchmark(SUPERPIXEL_VARIANTS, limit=args.limit)
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(format_markdown(res), encoding="utf-8")
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
