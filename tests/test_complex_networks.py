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
