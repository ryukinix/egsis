from egsis import superpixels
import numpy


def test_superpixel_centroids():
    example = numpy.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0],
        ]
    )
    expected = {
        0: [1, 1],
        1: [1, 1]
    }
    assert superpixels.superpixel_centroids(example) == expected


def test_superpixel_max_radius():
    example = numpy.array(
        [
            [0, 0, 0, 0],
            [0, 1, 1, 1],
            [0, 1, 1, 1],
            [0, 1, 1, 1],
        ]
    )
    expected = 2
    centroids = superpixels.superpixel_centroids(example)
    assert superpixels.superpixels_max_radius(example, centroids) == expected


def test_superpixel_max_radius_non_square():
    example = numpy.zeros((4, 10), dtype=int)
    example[1:4, 5:10] = 1
    centroids = superpixels.superpixel_centroids(example)
    # Superpixel 1 spans x in [5..9] (center x=7, half-width 2) and y in [1..3] (center y=2, half-height 1)
    assert centroids[1] == [7, 2]
    assert superpixels.superpixels_max_radius(example, centroids) >= 2


def test_build_superpixels_all_methods():
    img = numpy.zeros((48, 48, 3), dtype=numpy.uint8)
    img[:, :, 2] = 180
    img[12:36, 12:36, 1] = 220
    img[12:36, 12:36, 2] = 40
    for method in ("slic", "slico", "watershed", "felzenszwalb"):
        segs = superpixels.build_superpixels(
            img,
            method=method,
            n_segments=25,
            felzenszwalb_scale=40.0,
            felzenszwalb_min_size=15,
        )
        assert segs.shape == (48, 48)
        uniq = numpy.unique(segs)
        assert uniq[0] == 0
        assert uniq[-1] == len(uniq) - 1
        assert len(uniq) >= 2
