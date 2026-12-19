import base64
import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from skimage import data as skdata
from skimage.segmentation import find_boundaries
from skimage.util import img_as_ubyte

from egsis.model import EGSIS
from egsis.web.schemas import (
    ParticleFrame,
    ParticleWalkData,
    SampleInfo,
    SegmentationParams,
    SuperpixelParams,
)


GRABCUT_DIR = Path("datasets/grabcut/data")
CURATED_GRABCUT = [
    ("flower", "Flower (GrabCut)", "flower.jpg"),
    ("sheep", "Sheep (GrabCut)", "sheep.jpg"),
    ("teddy", "Teddy (GrabCut)", "teddy.jpg"),
    ("airplane", "Airplane (GrabCut)", "37073.jpg"),
    ("fullmoon", "Full Moon (GrabCut)", "fullmoon.bmp"),
    ("person5", "Person (GrabCut)", "person5.jpg"),
]

_SAMPLE_CACHE: Dict[str, Tuple[str, np.ndarray]] = {}


def _load_samples() -> Dict[str, Tuple[str, np.ndarray]]:
    if _SAMPLE_CACHE:
        return _SAMPLE_CACHE

    builtins = [
        ("cat", "Cat (skimage)", img_as_ubyte(skdata.cat())),
        ("astronaut", "Astronaut (skimage)", img_as_ubyte(skdata.astronaut())),
        ("coffee", "Coffee (skimage)", img_as_ubyte(skdata.coffee())),
    ]
    for sample_id, name, arr in builtins:
        _SAMPLE_CACHE[sample_id] = (name, arr)

    if GRABCUT_DIR.exists():
        for sample_id, name, fname in CURATED_GRABCUT:
            fpath = GRABCUT_DIR / fname
            if fpath.exists():
                with Image.open(fpath) as im:
                    _SAMPLE_CACHE[sample_id] = (name, np.array(im.convert("RGB")))

    return _SAMPLE_CACHE


def list_samples() -> List[SampleInfo]:
    samples = _load_samples()
    return [
        SampleInfo(
            id=sid,
            name=name,
            width=int(arr.shape[1]),
            height=int(arr.shape[0]),
        )
        for sid, (name, arr) in samples.items()
    ]


def get_sample_png(sample_id: str) -> bytes:
    samples = _load_samples()
    if sample_id not in samples:
        raise KeyError(f"Unknown sample: {sample_id}")
    _, arr = samples[sample_id]
    return encode_rgb_png(arr)


def encode_rgb_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def encode_gray_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_rgba_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def decode_rgb_image(raw: bytes, max_dim: int = 1024) -> np.ndarray:
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            rgb = rgb.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS,
            )
        return np.array(rgb, dtype=np.uint8)


def decode_label_mask(raw: bytes, expected_shape: Tuple[int, int]) -> np.ndarray:
    h, w = expected_shape
    with Image.open(io.BytesIO(raw)) as im:
        gray = im.convert("L")
        if gray.size != (w, h):
            gray = gray.resize((w, h), Image.Resampling.NEAREST)
        return np.array(gray, dtype=np.int64)


def build_superpixel_boundaries_rgba(segments: np.ndarray) -> bytes:
    boundaries = find_boundaries(segments, mode="inner")
    h, w = segments.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[boundaries] = [255, 255, 255, 210]
    return encode_rgba_png(rgba)


def run_superpixels(
    img: np.ndarray,
    params: SuperpixelParams,
) -> Tuple[np.ndarray, bytes, float]:
    t0 = time.perf_counter()
    model = EGSIS(
        superpixel_method=params.superpixel_method,
        superpixel_segments=params.superpixel_segments,
        superpixel_sigma=params.superpixel_sigma,
        superpixel_compactness=params.superpixel_compactness,
        superpixel_slic_zero=params.superpixel_slic_zero,
        superpixel_watershed_compactness=params.superpixel_watershed_compactness,
        superpixel_felzenszwalb_scale=params.superpixel_felzenszwalb_scale,
        superpixel_felzenszwalb_min_size=params.superpixel_felzenszwalb_min_size,
    )
    segments = model.build_superpixels(img)
    overlay = build_superpixel_boundaries_rgba(segments)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return segments, overlay, elapsed_ms


def encode_segments_index_png_b64(
    segments: np.ndarray,
    node_to_idx: Dict[int, int],
) -> str:
    """Encode per-pixel superpixel node index (0..65535) into a lossless RGB PNG."""
    max_seg = int(segments.max()) if segments.size else 0
    lut = np.zeros(max_seg + 1, dtype=np.int32)
    for seg_id, idx in node_to_idx.items():
        if 0 <= seg_id <= max_seg:
            lut[seg_id] = idx
    idx_map = lut[segments]
    h, w = segments.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 0] = (idx_map & 0xFF).astype(np.uint8)
    rgb[:, :, 1] = ((idx_map >> 8) & 0xFF).astype(np.uint8)
    return base64.b64encode(encode_rgb_png(rgb)).decode("ascii")


def compute_node_centroids(
    segments: np.ndarray,
    node_list: List[int],
) -> List[List[int]]:
    """Fast vectorized (x, y) centroid calculation aligned to LCU node order."""
    h, w = segments.shape
    seg_flat = segments.ravel()
    max_seg = int(seg_flat.max()) if seg_flat.size else 0
    counts = np.bincount(seg_flat, minlength=max_seg + 1).astype(np.float64)
    ys, xs = np.indices((h, w))
    sum_x = np.bincount(seg_flat, weights=xs.ravel(), minlength=max_seg + 1)
    sum_y = np.bincount(seg_flat, weights=ys.ravel(), minlength=max_seg + 1)
    centroids: List[List[int]] = []
    for node in node_list:
        c = counts[node] if 0 <= node <= max_seg else 0.0
        if c > 0.0:
            centroids.append([int(round(sum_x[node] / c)), int(round(sum_y[node] / c))])
        else:
            centroids.append([0, 0])
    return centroids


def run_segmentation(
    img: np.ndarray,
    labels: np.ndarray,
    params: SegmentationParams,
) -> Tuple[np.ndarray, np.ndarray, List[int], bytes, float, Optional[ParticleWalkData]]:
    unique_nonzero = sorted(int(c) for c in np.unique(labels) if c > 0)
    if len(unique_nonzero) < 2:
        raise ValueError(
            "Anote pelo menos 2 classes distintas na imagem antes de segmentar."
        )

    # Remap arbitrary positive class IDs to contiguous 1..C for LCU
    forward_map = {orig: idx + 1 for idx, orig in enumerate(unique_nonzero)}
    reverse_map = {idx + 1: orig for idx, orig in enumerate(unique_nonzero)}
    remapped = np.zeros_like(labels, dtype=np.int64)
    for orig, contig in forward_map.items():
        remapped[labels == orig] = contig

    t0 = time.perf_counter()
    model = EGSIS(
        superpixel_method=params.superpixel_method,
        superpixel_segments=params.superpixel_segments,
        superpixel_sigma=params.superpixel_sigma,
        superpixel_compactness=params.superpixel_compactness,
        superpixel_slic_zero=params.superpixel_slic_zero,
        superpixel_watershed_compactness=params.superpixel_watershed_compactness,
        superpixel_felzenszwalb_scale=params.superpixel_felzenszwalb_scale,
        superpixel_felzenszwalb_min_size=params.superpixel_felzenszwalb_min_size,
        feature_extraction=params.feature_extraction,
        feature_similarity=params.feature_similarity,
        feature_rbf_scale=params.feature_rbf_scale,
        feature_border_contrast_weight=params.feature_border_contrast_weight,
        feature_border_scale=params.feature_border_scale,
        lcu_competition_level=params.lcu_competition_level,
        lcu_max_iter=params.lcu_max_iter,
        lcu_weighted_degree=params.lcu_weighted_degree,
        lcu_weighted_vote=params.lcu_weighted_vote,
        lcu_balanced_budget=params.lcu_balanced_budget,
        lcu_boundary_attenuation=params.lcu_boundary_attenuation,
        lcu_record_history=params.record_history,
        lcu_max_history_frames=params.max_history_frames,
    )
    mask_contig = model.fit_predict_segmentation_mask(img, remapped)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mask_out = np.zeros_like(mask_contig, dtype=np.uint8)
    for contig, orig in reverse_map.items():
        mask_out[mask_contig == contig] = orig

    particle_walk: Optional[ParticleWalkData] = None
    if params.record_history and model.lcu_model is not None and model.particle_history:
        node_list = model.lcu_model._node_list
        node_to_idx = model.lcu_model._node_to_idx
        centroids = compute_node_centroids(model.segments, node_list)
        edges = [
            [int(node_to_idx[u]), int(node_to_idx[v])]
            for u, v in model.G.edges()
            if u in node_to_idx and v in node_to_idx
        ]
        frames: List[ParticleFrame] = []
        for raw_frame in model.particle_history:
            remapped_nodes = [
                reverse_map.get(cls_id, 0) if cls_id > 0 else 0
                for cls_id in raw_frame["node_class"]
            ]
            remapped_flows = [
                [src, dst, reverse_map.get(cls_id, cls_id), strength]
                for src, dst, cls_id, strength in raw_frame["flows"]
            ]
            frames.append(
                ParticleFrame(
                    iteration=int(raw_frame["iteration"]),
                    node_class=remapped_nodes,
                    node_energy=raw_frame["node_energy"],
                    flows=remapped_flows,
                )
            )
        particle_walk = ParticleWalkData(
            centroids=centroids,
            edges=edges,
            segments_png_b64=encode_segments_index_png_b64(model.segments, node_to_idx),
            max_iter=params.lcu_max_iter,
            frames=frames,
        )

    overlay = build_superpixel_boundaries_rgba(model.segments)
    return mask_out, model.segments, unique_nonzero, overlay, elapsed_ms, particle_walk


def export_transparent_png(
    img: np.ndarray,
    mask: np.ndarray,
    selected_classes: List[int],
) -> bytes:
    if not selected_classes:
        raise ValueError("Selecione pelo menos um segmento para exportar.")
    keep = np.isin(mask, selected_classes)
    h, w, _ = img.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = img
    rgba[:, :, 3] = np.where(keep, 255, 0).astype(np.uint8)
    return encode_rgba_png(rgba)
