from typing import Dict, List, Literal, Tuple

import numpy
from skimage.color import rgb2lab
from skimage.filters import gaussian, sobel
from skimage.segmentation import felzenszwalb, slic, watershed

SuperpixelMethod = Literal["slic", "slico", "watershed", "felzenszwalb"]

build_superpixels_from_image = slic


def _relabel_contiguous_zero(segments: numpy.ndarray) -> numpy.ndarray:
    """Ensure superpixel IDs are contiguous 0..K-1 integers."""
    _, inv = numpy.unique(segments, return_inverse=True)
    return inv.reshape(segments.shape).astype(numpy.int64)


def build_superpixels(
    img: numpy.ndarray,
    method: SuperpixelMethod = "felzenszwalb",
    n_segments: int = 600,
    compactness: float = 20.0,
    sigma: float = 0.8,
    slic_zero: bool = False,
    watershed_compactness: float = 0.001,
    felzenszwalb_scale: float = 60.0,
    felzenszwalb_min_size: int = 30,
) -> numpy.ndarray:
    """Build 0-indexed contiguous superpixels using the selected skimage method."""
    if method == "slic":
        segs = slic(
            img,
            n_segments=n_segments,
            compactness=compactness,
            sigma=sigma,
            slic_zero=slic_zero,
        )
        return _relabel_contiguous_zero(segs)
    if method == "slico":
        segs = slic(
            img,
            n_segments=n_segments,
            sigma=sigma,
            slic_zero=True,
        )
        return _relabel_contiguous_zero(segs)
    if method == "watershed":
        lab = rgb2lab(img)
        if sigma > 0.0:
            lab = gaussian(lab, sigma=sigma, channel_axis=-1)
        g_l = sobel(lab[:, :, 0] / 100.0)
        g_a = sobel(lab[:, :, 1] / 128.0)
        g_b = sobel(lab[:, :, 2] / 128.0)
        grad = numpy.sqrt(g_l * g_l + g_a * g_a + g_b * g_b)
        segs = watershed(
            grad,
            markers=n_segments,
            compactness=watershed_compactness,
        )
        return _relabel_contiguous_zero(segs)
    if method == "felzenszwalb":
        segs = felzenszwalb(
            img,
            scale=felzenszwalb_scale,
            sigma=sigma,
            min_size=felzenszwalb_min_size,
        )
        return _relabel_contiguous_zero(segs)
    raise ValueError(f"Unknown superpixel method: {method}")


def _calculate_centroid(points: List[numpy.ndarray]) -> List[int]:
    centroid: numpy.ndarray = sum(points)/len(points)  # type: ignore
    return centroid.round().astype(int).tolist()


def superpixel_centroids(segments: numpy.ndarray) -> Dict[int, List[int]]:
    """Computer the centrois of each superpixel

    Parameters
    ----------
    segments: numpy.array
        Segments of image as superpixel

    Returns
    ------
    centroids: Dict[int, List[int]]
        Dictionary with keys as superpixel label and values as (x, y)
        point of centroid.
    """
    superpixel_points: Dict[int, List[numpy.ndarray]] = {}
    height, width = segments.shape
    for y in range(height):
        for x in range(width):
            superpixel = int(segments[y][x])
            point = numpy.array([x, y])
            superpixel_points.setdefault(superpixel, []).append(point)

    return {
        superpixel: _calculate_centroid(points)
        for superpixel, points in superpixel_points.items()
    }


def _check_point_inside_superpixel(
    segments: numpy.ndarray,
    superpixel_label: int,
    point: Tuple[int, int],
):
    height, width = segments.shape
    y, x = point
    restrictions = [
        x < width,
        y < height,
        x >= 0,
        y >= 0
    ]

    if not all(restrictions):
        return False

    return segments[y, x] == superpixel_label


def superpixels_max_radius(
    segments: numpy.ndarray,
    centroids: Dict[int, List[int]]
) -> int:
    """Calculate the max diameter size in the matrix of segments.

    By using a squared expantion, it tries to calculate optimally the
    max diameter of all superpixels.

    Parameters
    ----------
    segments : numpy.ndarray shape=(height, width)
         Matrix of segments, each value being the label of superpixel
    centroids : Dict[int, List[int]]
         Map of centroids for each superpixel.
         Each key represents the label of superpixel
         Values represents the point of the centroid.

    Return
    ------
    max_diameter : int
        To be used to crop superpixels
    """
    radius = 1
    superpixel_labels = set(centroids.keys())
    while len(superpixel_labels) > 1:
        for superpixel in superpixel_labels.copy():
            centroid_pos = centroids[superpixel]
            x, y = centroid_pos
            search_points = [
                (y + radius, x),
                (y, x + radius),
                (y - radius, x),
                (y, x - radius),
                (y + radius, x + radius),
                (y - radius, x + radius),
                (y + radius, x - radius),
                (y - radius, x - radius),
            ]
            square_inside_of_superpixel = any(
                _check_point_inside_superpixel(
                    segments,
                    superpixel,
                    p
                )
                for p in search_points
            )
            if not square_inside_of_superpixel:
                superpixel_labels.remove(superpixel)
        if len(superpixel_labels) > 0:
            radius += 1
    return radius
