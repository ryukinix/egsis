from typing import Dict, Callable, Tuple, Optional

import numpy
import networkx
from skimage.color import rgb2lab

from egsis import superpixels
from egsis import features


def complex_network_from_segments(segments: numpy.ndarray) -> networkx.Graph:
    """Build complex network from segments of superpixel.

    Parameters:
    -----------
    segments: numpy.array
        Segments of image as superpixel

    Returns
    -------
    Undirected Graph (networkx.Graph)
    """
    graph = networkx.Graph()
    nodes = [int(n) for n in numpy.unique(segments)]
    graph.add_nodes_from(nodes)

    edge_chunks = []
    if segments.shape[0] > 1:
        v_mask = segments[:-1, :] != segments[1:, :]
        if numpy.any(v_mask):
            edge_chunks.append(
                numpy.stack(
                    [segments[:-1, :][v_mask], segments[1:, :][v_mask]],
                    axis=1,
                )
            )
    if segments.shape[1] > 1:
        h_mask = segments[:, :-1] != segments[:, 1:]
        if numpy.any(h_mask):
            edge_chunks.append(
                numpy.stack(
                    [segments[:, :-1][h_mask], segments[:, 1:][h_mask]],
                    axis=1,
                )
            )

    if edge_chunks:
        pairs = numpy.vstack(edge_chunks)
        pairs.sort(axis=1)
        unique_edges = numpy.unique(pairs, axis=0)
        graph.add_edges_from((int(u), int(v)) for u, v in unique_edges)

    return graph


def compute_node_labels(
    graph: networkx.Graph,
    segments: numpy.ndarray,
    labels: numpy.ndarray
) -> networkx.Graph:
    """Add node label based on superpixel and img pixel labels"""
    flat_s = segments.ravel()
    flat_y = labels.ravel()
    nz_mask = flat_y != 0
    if not numpy.any(nz_mask):
        for v in graph.nodes:
            graph.nodes[v]["label"] = 0
        return graph

    nz_s = flat_s[nz_mask]
    nz_y = flat_y[nz_mask]
    classes = [int(c) for c in numpy.unique(nz_y)]
    max_node = int(max(graph.nodes)) + 1
    counts = numpy.vstack([
        numpy.bincount(nz_s, weights=(nz_y == c), minlength=max_node)
        for c in classes
    ])
    for v in graph.nodes:
        col = counts[:, int(v)]
        if col.max() == 0:
            graph.nodes[v]["label"] = 0
        else:
            graph.nodes[v]["label"] = classes[int(numpy.argmax(col))]

    return graph


def compute_node_features(
    graph: networkx.Graph,
    img: numpy.ndarray,
    segments: numpy.ndarray,
    feature_method: features.FeaturesMethods,
    crop_image: bool = True,
    erase_color: Optional[int] = None,
) -> networkx.Graph:
    if feature_method == "cielab_grad":
        node_ids = [int(v) for v in graph.nodes]
        feats = features.extract_superpixel_features_cielab_grad(
            img=img,
            segments=segments,
            node_ids=node_ids,
        )
        for v in graph.nodes:
            graph.nodes[v]["features"] = feats[int(v)]
        return graph

    centroids = superpixels.superpixel_centroids(segments) if crop_image else None
    max_radius = (
        superpixels.superpixels_max_radius(segments, centroids)
        if crop_image and centroids is not None
        else None
    )
    for v in graph.nodes:
        graph.nodes[v]["features"] = features.feature_extraction_segment(
            img=img,
            segments=segments,
            label=v,
            max_radius=max_radius,
            centroid=centroids[v] if centroids is not None else None,
            erase_color=erase_color,
            feature_method=feature_method
        )
    return graph


def compute_edge_weights_adaptive_rbf(
    graph: networkx.Graph,
    rbf_scale: float = 0.5,
) -> networkx.Graph:
    """Compute scale-invariant adaptive RBF edge weights using median edge distance."""
    edges = list(graph.edges)
    if not edges:
        return graph
    dists = numpy.array([
        float(numpy.linalg.norm(
            graph.nodes[vi]["features"] - graph.nodes[vj]["features"]
        ))
        for vi, vj in edges
    ])
    sigma = max(float(numpy.median(dists)) * rbf_scale, 1e-6)
    weights = numpy.exp(-(dists * dists) / (2.0 * sigma * sigma))
    similarities = {
        edge: float(w)
        for edge, w in zip(edges, weights)
    }
    networkx.set_edge_attributes(graph, similarities, "weight")
    return graph


def compute_edge_weights_self_tuning_rbf(
    graph: networkx.Graph,
    rbf_scale: float = 1.0,
) -> networkx.Graph:
    """Self-tuning local RBF (Zelnik-Manor & Perona): exp(-d_ij^2 / (2 * sigma_i * sigma_j))."""
    edges = list(graph.edges)
    if not edges:
        return graph
    node_dists: Dict[int, list] = {int(n): [] for n in graph.nodes}
    edge_dists = []
    for vi, vj in edges:
        d = float(numpy.linalg.norm(
            graph.nodes[vi]["features"] - graph.nodes[vj]["features"]
        ))
        edge_dists.append(d)
        node_dists[int(vi)].append(d)
        node_dists[int(vj)].append(d)

    global_med = max(float(numpy.median(edge_dists)), 1e-6)
    local_sigma: Dict[int, float] = {}
    for n, ds in node_dists.items():
        s = float(numpy.median(ds)) if ds else global_med
        local_sigma[n] = max(s * rbf_scale, 1e-6)

    similarities = {}
    for (vi, vj), d in zip(edges, edge_dists):
        denom = 2.0 * local_sigma[int(vi)] * local_sigma[int(vj)]
        similarities[(vi, vj)] = float(numpy.exp(-(d * d) / max(denom, 1e-12)))
    networkx.set_edge_attributes(graph, similarities, "weight")
    return graph


def apply_border_contrast_barrier(
    graph: networkx.Graph,
    img: numpy.ndarray,
    segments: numpy.ndarray,
    border_scale: float = 0.5,
) -> networkx.Graph:
    """Attenuate edge weights using direct CIELAB contrast across shared border pixels."""
    edges = list(graph.edges)
    if not edges:
        return graph

    lab = rgb2lab(img)
    pair_chunks = []
    diff_chunks = []

    if segments.shape[0] > 1:
        v_mask = segments[:-1, :] != segments[1:, :]
        if numpy.any(v_mask):
            p = numpy.stack([segments[:-1, :][v_mask], segments[1:, :][v_mask]], axis=1)
            d = numpy.linalg.norm(lab[:-1, :][v_mask] - lab[1:, :][v_mask], axis=1)
            pair_chunks.append(p)
            diff_chunks.append(d)

    if segments.shape[1] > 1:
        h_mask = segments[:, :-1] != segments[:, 1:]
        if numpy.any(h_mask):
            p = numpy.stack([segments[:, :-1][h_mask], segments[:, 1:][h_mask]], axis=1)
            d = numpy.linalg.norm(lab[:, :-1][h_mask] - lab[:, 1:][h_mask], axis=1)
            pair_chunks.append(p)
            diff_chunks.append(d)

    if not pair_chunks:
        return graph

    pairs = numpy.vstack(pair_chunks)
    pairs.sort(axis=1)
    diffs = numpy.concatenate(diff_chunks)

    # Encode (u, v) into single int64 key for fast vectorized aggregation
    max_id = int(segments.max()) + 1
    keys = pairs[:, 0].astype(numpy.int64) * max_id + pairs[:, 1].astype(numpy.int64)
    uniq_keys, inv, counts = numpy.unique(keys, return_inverse=True, return_counts=True)
    mean_diffs = numpy.bincount(inv, weights=diffs) / numpy.maximum(counts, 1)

    sigma_b = max(float(numpy.median(mean_diffs)) * border_scale, 1e-6)
    border_aff = numpy.exp(-(mean_diffs * mean_diffs) / (2.0 * sigma_b * sigma_b))
    aff_map = {int(k): float(a) for k, a in zip(uniq_keys.tolist(), border_aff.tolist())}

    updated = {}
    for vi, vj in edges:
        a, b = (int(vi), int(vj)) if int(vi) < int(vj) else (int(vj), int(vi))
        k = a * max_id + b
        factor = aff_map.get(k, 1.0)
        updated[(vi, vj)] = float(graph.edges[vi, vj].get("weight", 1.0)) * factor
    networkx.set_edge_attributes(graph, updated, "weight")
    return graph


def compute_edge_weights(
    graph: networkx.Graph,
    similarity_function: Callable
) -> networkx.Graph:
    """It assumes that the graph already have node with features."""
    similarities: Dict[Tuple[int, int], float] = {}
    for (vi, vj) in graph.edges:
        xi, xj = graph.nodes[vi]["features"], graph.nodes[vj]["features"]
        similarities[(vi, vj)] = similarity_function(xi, xj)
    networkx.set_edge_attributes(graph, similarities, "weight")
    return graph


def draw_complex_network(
    graph: networkx.Graph,
    segments: numpy.ndarray,
    ax=None,
    node_color='#ff0000',
    node_size=10,
    color_map=None,
):
    """Draw complex network in predefined layout based in the segments.

    This function draws the vertexes in the centroid of its segment.

    It can be used to draw complex_network semantically over the image
    and its segments. Useful for comprehension.
    """
    networkx.draw_networkx(
        graph,
        node_size=node_size,
        arrows=False,
        alpha=1,
        ax=ax,
        node_color=node_color,
        edge_color='#f8fc03',
        width=0.8,
        with_labels=False,
        pos=superpixels.superpixel_centroids(segments)
    )
