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
