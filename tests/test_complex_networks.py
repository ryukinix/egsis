import networkx as nx
import numpy

from egsis import complex_networks


def test_complex_network_from_segments():
    example = numpy.array(
        [
            [1, 2, 2],
            [1, 2, 2],
            [0, 0, 3],
        ]
    )
    expected = nx.Graph({
        0: {1, 2, 3},
        1: {0, 2},
        2: {0, 1, 3},
        3: {0, 2},
    })

    got = complex_networks.complex_network_from_segments(example)
    assert nx.utils.graphs_equal(got, expected), f"{expected}, {got}"


def test_draw_complex_network():
    complex_networks.draw_complex_network(
        nx.Graph(
            {
                0: {1},
                1: {0},
            },
        ),
        numpy.array(
            [
                [0, 0],
                [1, 1]
            ]
        )
    )


def test_compute_edge_weights_adaptive_rbf():
    G = nx.Graph()
    G.add_node(0, features=numpy.array([0.0, 0.0]))
    G.add_node(1, features=numpy.array([0.1, 0.0]))
    G.add_node(2, features=numpy.array([5.0, 0.0]))
    G.add_edges_from([(0, 1), (1, 2)])
    complex_networks.compute_edge_weights_adaptive_rbf(G, rbf_scale=0.5)
    w01 = G[0][1]["weight"]
    w12 = G[1][2]["weight"]
    assert 0.0 < w12 < w01 <= 1.0


def test_compute_edge_weights_self_tuning_rbf():
    G = nx.Graph()
    G.add_node(0, features=numpy.array([0.0, 0.0]))
    G.add_node(1, features=numpy.array([0.05, 0.0]))
    G.add_node(2, features=numpy.array([0.5, 0.0]))
    G.add_node(3, features=numpy.array([1.5, 0.0]))
    G.add_edges_from([(0, 1), (1, 2), (2, 3)])
    complex_networks.compute_edge_weights_self_tuning_rbf(G, rbf_scale=1.0)
    assert 0.0 < G[1][2]["weight"] < G[0][1]["weight"] <= 1.0


def test_apply_border_contrast_barrier():
    img = numpy.full((16, 16, 3), 230, dtype=numpy.uint8)
    # Dark high-contrast right half
    img[:, 8:, :] = 20
    segments = numpy.zeros((16, 16), dtype=numpy.int64)
    segments[:8, :8] = 0
    segments[8:, :8] = 1
    segments[:, 8:] = 2
    G = complex_networks.complex_network_from_segments(segments)
    for u, v in G.edges:
        G[u][v]["weight"] = 1.0
    complex_networks.apply_border_contrast_barrier(G, img, segments, border_scale=0.5)
    # Edge (0, 1) is inside the bright half; edge (0, 2) crosses the bright->dark border
    assert G[0][2]["weight"] < G[0][1]["weight"]
