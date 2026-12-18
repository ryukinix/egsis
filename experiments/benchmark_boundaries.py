"""Reproducible GrabCut boundary-error benchmark for EGSIS/LCU variations."""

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


DEFAULT_VARIANTS: List[Dict[str, Any]] = [
    {
        "id": "V0",
        "name": "Baseline (master v2)",
        "params": {
            "lcu_balanced_budget": False,
            "lcu_boundary_attenuation": 0.0,
            "feature_border_contrast_weight": False,
        },
    },
    {
        "id": "V1",
        "name": "Balanced Budget",
        "params": {"lcu_balanced_budget": True},
    },
    {
        "id": "V2a",
        "name": "Boundary Atten (a=0.5)",
        "params": {"lcu_boundary_attenuation": 0.5},
    },
    {
        "id": "V2b",
        "name": "Boundary Atten (a=1.0)",
        "params": {"lcu_boundary_attenuation": 1.0},
    },
    {
        "id": "V3",
        "name": "Border Contrast Barrier",
        "params": {"feature_border_contrast_weight": True, "feature_border_scale": 0.5},
    },
    {
        "id": "V4",
        "name": "Self-Tuning Local RBF",
        "params": {"feature_similarity": "self_tuning_rbf", "feature_rbf_scale": 1.0},
    },
    {
        "id": "V5",
        "name": "Affinity Vote (g=1.0)",
        "params": {"lcu_vote_affinity_power": 1.0},
    },
    {
        "id": "V6a",
        "name": "V1 + V2b (Bal + Atten)",
        "params": {
            "lcu_balanced_budget": True,
            "lcu_boundary_attenuation": 1.0,
        },
    },
    {
        "id": "V6b",
        "name": "V1 + V2b + V3 (Full)",
        "params": {
            "lcu_balanced_budget": True,
            "lcu_boundary_attenuation": 1.0,
            "feature_border_contrast_weight": True,
            "feature_border_scale": 0.5,
        },
    },
    {
        "id": "V6c",
        "name": "V1 + V2c(a=2) + V3",
        "params": {
            "lcu_balanced_budget": True,
            "lcu_boundary_attenuation": 2.0,
            "feature_border_contrast_weight": True,
            "feature_border_scale": 0.4,
        },
    },
    {
        "id": "V6d",
        "name": "V1+V2b+V3+RBF(0.35)",
        "params": {
            "lcu_balanced_budget": True,
            "lcu_boundary_attenuation": 1.0,
            "feature_border_contrast_weight": True,
            "feature_border_scale": 0.4,
            "feature_rbf_scale": 0.35,
        },
    },
]


def compute_oracle_superpixel_mask(segments: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Upper bound achievable given SLIC superpixels: assign majority ground truth per superpixel."""
    flat_s = segments.ravel()
    flat_y = y_true.ravel()
    max_id = int(flat_s.max()) + 1
    counts = np.bincount(flat_s, minlength=max_id)
    fg_counts = np.bincount(flat_s, weights=flat_y, minlength=max_id)
    sp_label = (fg_counts >= (counts / 2.0)).astype(np.uint8)
    return sp_label[segments]


def evaluate_prediction(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "iou": float(metrics.iou(y_true, y_pred)),
        "f1": float(metrics.f1(y_true, y_pred)),
        "precision": float(metrics.precision(y_true, y_pred)),
        "recall": float(metrics.recall(y_true, y_pred)),
        "err": float(metrics.err(y_true, y_pred)),
        "b3_err": float(metrics.boundary_error_rate(y_true, y_pred, band_px=3)),
        "b3_iou": float(metrics.boundary_iou(y_true, y_pred, band_px=3)),
        "b3_f1": float(metrics.boundary_f1(y_true, y_pred, band_px=3)),
        "b5_err": float(metrics.boundary_error_rate(y_true, y_pred, band_px=5)),
    }


def run_benchmark(
    variants: List[Dict[str, Any]],
    image_names: Optional[List[str]] = None,
    limit: Optional[int] = None,
    superpixel_segments: int = 600,
    lcu_max_iter: int = 100,
) -> Dict[str, Any]:
    logger.remove()
    if image_names:
        dataset = [grabcut.get_labeled_image_by_name(name) for name in image_names]
    else:
        dataset = sorted(grabcut.get_all_dataset(), key=lambda x: x.fname)
        if limit is not None:
            dataset = dataset[:limit]

    # Precompute SLIC superpixels + base graph (node labels + CIELAB features) once per image
    from egsis import complex_networks as cn, labeling, lcu as lcu_mod

    precomputed = []
    oracle_rows = []
    for item in dataset:
        y_true = item.y_true().astype(np.uint8)
        y_train = item.y_train()
        base_model = EGSIS(superpixel_segments=superpixel_segments)
        segments = base_model.build_superpixels(item.data)
        base_G = cn.complex_network_from_segments(segments)
        cn.compute_node_labels(graph=base_G, segments=segments, labels=y_train)
        cn.compute_node_features(
            graph=base_G,
            img=item.data,
            segments=segments,
            feature_method="cielab_grad",
        )
        oracle_mask = compute_oracle_superpixel_mask(segments, y_true)
        oracle_rows.append(evaluate_prediction(y_true, oracle_mask))
        precomputed.append((item, y_true, y_train, segments, base_G))

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        keys = rows[0].keys()
        out: Dict[str, float] = {}
        for k in keys:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            out[f"mean_{k}"] = float(vals.mean())
            out[f"std_{k}"] = float(vals.std())
        return out

    results: Dict[str, Any] = {
        "n_images": len(precomputed),
        "superpixel_segments": superpixel_segments,
        "lcu_max_iter": lcu_max_iter,
        "oracle_slic": _agg(oracle_rows),
        "variants": [],
    }

    for var in variants:
        rows = []
        per_image: Dict[str, Dict[str, float]] = {}
        for item, y_true, y_train, segments, base_G in precomputed:
            t0 = time.perf_counter()
            model = EGSIS(
                superpixel_segments=superpixel_segments,
                lcu_max_iter=lcu_max_iter,
                **var["params"],
            )
            G = base_G.copy()
            if model.feature_similarity_name == "adaptive_rbf":
                cn.compute_edge_weights_adaptive_rbf(G, rbf_scale=model.feature_rbf_scale)
            elif model.feature_similarity_name == "self_tuning_rbf":
                cn.compute_edge_weights_self_tuning_rbf(G, rbf_scale=model.feature_rbf_scale)
            else:
                cn.compute_edge_weights(G, similarity_function=model.feature_similarity)  # type: ignore
            if model.feature_border_contrast_weight:
                cn.apply_border_contrast_barrier(
                    G, item.data, segments, border_scale=model.feature_border_scale
                )

            n_classes = len(np.unique(y_train)) - 1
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
            subs = cd.fit_predict(G)
            G_pred = cd.classify_vertexes(subs)
            sp_labels = {node: G_pred.nodes[node]["label"] for node in G_pred.nodes}
            mask_pred = labeling.create_segmentation_mask(segments, sp_labels)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            y_pred_bin = (mask_pred == 2).astype(np.uint8)
            m = evaluate_prediction(y_true, y_pred_bin)
            m["elapsed_ms"] = elapsed_ms
            rows.append(m)
            per_image[item.fname] = m

        summary = _agg(rows)
        results["variants"].append(
            {
                "id": var["id"],
                "name": var["name"],
                "params": var["params"],
                "summary": summary,
                "per_image": per_image,
            }
        )
        print(
            f"{var['id']:4s} | {var['name']:24s} | "
            f"IoU={summary['mean_iou']:.4f} | F1={summary['mean_f1']:.4f} | "
            f"ERR={summary['mean_err']*100:5.2f}% | "
            f"B3-ERR={summary['mean_b3_err']*100:5.2f}% | "
            f"B3-IoU={summary['mean_b3_iou']:.4f} | "
            f"ms={summary['mean_elapsed_ms']:6.1f}",
            flush=True,
        )

    return results


def format_markdown_report(results: Dict[str, Any]) -> str:
    lines = [
        "# GrabCut Boundary Ablation Study (EGSIS / LCU)",
        "",
        f"- **Dataset:** GrabCut (`{results['n_images']}` images, lasso scribbles)",
        f"- **Superpixels:** SLIC (`n_segments={results['superpixel_segments']}`), `lcu_max_iter={results['lcu_max_iter']}`",
        "",
        "## Summary Table",
        "",
        "| ID | Variation | IoU | F1 | Precision | Recall | Global ERR | B3-ERR (3px) | B3-IoU | B5-ERR (5px) | ms/img |",
        "|----|-----------|-----|----|-----------|--------|------------|--------------|--------|--------------|--------|",
    ]
    ora = results["oracle_slic"]
    lines.append(
        f"| **Oracle** | **SLIC Upper Bound** | **{ora['mean_iou']:.4f}** | **{ora['mean_f1']:.4f}** | "
        f"{ora['mean_precision']:.4f} | {ora['mean_recall']:.4f} | {ora['mean_err']*100:.2f}% | "
        f"**{ora['mean_b3_err']*100:.2f}%** | **{ora['mean_b3_iou']:.4f}** | {ora['mean_b5_err']*100:.2f}% | — |"
    )
    for v in results["variants"]:
        s = v["summary"]
        lines.append(
            f"| {v['id']} | {v['name']} | {s['mean_iou']:.4f} | {s['mean_f1']:.4f} | "
            f"{s['mean_precision']:.4f} | {s['mean_recall']:.4f} | {s['mean_err']*100:.2f}% | "
            f"{s['mean_b3_err']*100:.2f}% | {s['mean_b3_iou']:.4f} | {s['mean_b5_err']*100:.2f}% | "
            f"{s['mean_elapsed_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark LCU boundary variations on GrabCut")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of GrabCut images")
    parser.add_argument("--segments", type=int, default=600, help="SLIC superpixel count")
    parser.add_argument("--max-iter", type=int, default=100, help="LCU max_iter")
    parser.add_argument("--output-md", type=str, default=None, help="Write Markdown report path")
    parser.add_argument("--output-json", type=str, default=None, help="Write JSON results path")
    args = parser.parse_args()

    res = run_benchmark(
        variants=DEFAULT_VARIANTS,
        limit=args.limit,
        superpixel_segments=args.segments,
        lcu_max_iter=args.max_iter,
    )
    ora = res["oracle_slic"]
    print(
        f"ORAC | SLIC Upper Bound         | "
        f"IoU={ora['mean_iou']:.4f} | F1={ora['mean_f1']:.4f} | "
        f"ERR={ora['mean_err']*100:5.2f}% | "
        f"B3-ERR={ora['mean_b3_err']*100:5.2f}% | "
        f"B3-IoU={ora['mean_b3_iou']:.4f}",
        flush=True,
    )
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(format_markdown_report(res), encoding="utf-8")
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
