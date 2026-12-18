import random
import pytest
import networkx as nx

from egsis import LCU


@pytest.fixture
def graph() -> nx.Graph:
    classes = 2
    n_nodes = 30
    n_edges = 15
    r = lambda: random.randint(0, n_nodes)  # noqa
    nodes = [x for x in range(n_nodes)]
    initial_edges = [(r(), r()) for x in range(n_edges)]
    edges = [(u, v, {"weight": random.random()})
             for u, v in initial_edges if u != v]
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)
    for u in G.nodes:
        label = random.randint(0, classes)
        G.nodes[u]["label"] = label
        # print("Label random: ", label)
    return G


def test_lcu_sanity_check(graph):
    """Basic test checking sanity"""
    lcu = LCU(
        n_classes=2,
        competition_level=1,
        max_iter=20
    )
    sub_networks = lcu.fit_predict(graph)
    assert len(sub_networks) == 2
    g1, g2 = sub_networks
    # disjunct sets
    assert len(g1.edges) > 0
    assert len(g2.edges) > 0
    assert set(g1.edges) & set(g2.edges) == set()


def test_lcu_classify_vertexes(graph):
    """Assert if all vertexes are classified"""
    lcu = LCU(
        n_classes=2,
        competition_level=1,
        max_iter=10
    )
    sub_networks = lcu.fit_predict(graph)
    g = lcu.classify_vertexes(sub_networks)
    assert all(g.nodes[v]["label"] > 0 for v in g.nodes)


def test_lcu_bidirectional_transition_matrix():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)
    G.add_edge(0, 1, weight=0.8)
    G.add_edge(1, 2, weight=0.8)
    lcu = LCU(n_classes=2, competition_level=1, max_iter=1)
    lcu.init(G)
    P = lcu.probability(G)
    # Class 1 (index 0) can walk 0 -> 1 and 1 -> 0
    assert P[0, 0, 1] > 0
    assert P[0, 1, 0] > 0
    # Class 2 (index 1) can walk 2 -> 1 and 1 -> 2
    assert P[1, 2, 1] > 0
    assert P[1, 1, 2] > 0
    # Particles of class 1 cannot enter source of class 2
    assert P[0, 1, 2] == 0
    assert P[1, 1, 0] == 0


def test_lcu_particle_generation_rho_sums_to_one():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)
    G.add_node(3, label=1)
    G.add_edges_from([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 1.0}), (1, 3, {"weight": 1.0})])
    lcu = LCU(n_classes=2, competition_level=1, max_iter=1)
    lcu.init(G)
    rho_c0 = lcu.probability_of_new_particles(G, 0)
    rho_c1 = lcu.probability_of_new_particles(G, 1)
    assert abs(rho_c0.sum() - 1.0) < 1e-9
    assert abs(rho_c1.sum() - 1.0) < 1e-9
    assert rho_c0[1] == 0 and rho_c0[2] == 0
    assert rho_c1[0] == 0 and rho_c1[1] == 0 and rho_c1[3] == 0


def test_lcu_n0_no_class_id_bias():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)
    G.add_edges_from([(0, 1, {"weight": 1.0}), (1, 2, {"weight": 1.0})])
    lcu = LCU(n_classes=2, competition_level=1, max_iter=1)
    lcu.init(G)
    n0 = lcu.n0(G)
    # Nodes 0 (class 1) and 2 (class 2) have identical degree, so equal initial particles
    assert n0[0, 0] == n0[1, 2]


def test_lcu_synchronous_step_is_class_order_symmetric():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)
    G.add_edges_from([(0, 1, {"weight": 0.9}), (1, 2, {"weight": 0.9})])
    lcu = LCU(n_classes=2, competition_level=1, max_iter=5)
    lcu.fit_predict(G)
    # By symmetry, total accumulated domination on (0,1) by class 1 must equal (2,1) by class 2
    d_c0 = lcu.delta[0, 0, 1] + lcu.delta[0, 1, 0]
    d_c1 = lcu.delta[1, 2, 1] + lcu.delta[1, 1, 2]
    assert abs(d_c0 - d_c1) < 1e-9


def test_lcu_classify_vertexes_preserves_labeled_sources():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)  # isolated labeled source of class 2
    G.add_edge(0, 1, weight=1.0)
    lcu = LCU(n_classes=2, competition_level=1, max_iter=5)
    sub_networks = lcu.fit_predict(G)
    G_pred = lcu.classify_vertexes(sub_networks)
    assert G_pred.nodes[0]["label"] == 1
    assert G_pred.nodes[1]["label"] == 1
    assert G_pred.nodes[2]["label"] == 2


def test_lcu_weighted_degree_and_weighted_vote():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)
    # Unlabeled node 1 is strongly similar to class 2 (weight=0.95) and weakly to class 1 (weight=0.05)
    G.add_edge(0, 1, weight=0.05)
    G.add_edge(1, 2, weight=0.95)
    lcu = LCU(
        n_classes=2,
        competition_level=1,
        max_iter=20,
        weighted_degree=True,
        weighted_vote=True,
    )
    sub_networks = lcu.fit_predict(G)
    G_pred = lcu.classify_vertexes(sub_networks)
    assert G_pred.nodes[0]["label"] == 1
    assert G_pred.nodes[1]["label"] == 2
    assert G_pred.nodes[2]["label"] == 2


def test_lcu_survival_matches_eq_2_9_linear_competition():
    """Verify Eq. 2.9: survival = 1 - lambda * sigma (not (1 - sigma) ** lambda)."""
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=0)
    G.add_node(2, label=2)
    G.add_edge(0, 1, weight=1.0)
    G.add_edge(1, 2, weight=1.0)
    lcu = LCU(
        n_classes=2,
        competition_level=0.5,
        scale_particles=100,
        max_iter=1,
        weighted_degree=False,
        balanced_budget=False,
        boundary_attenuation=0.0,
    )
    lcu.fit_predict(G)
    # At t=0: S=0 -> sigma = 1 - 1/2 = 0.5
    # Eq. 2.9: survival = 1 - 0.5 * 0.5 = 0.75 (NOT (1 - 0.5)**0.5 = 0.7071)
    # Node 0 has deg=1, n0 = 100, weight=1.0 -> delta[0, 0, 1] = 100 * 1.0 * 0.75 = 75.0
    assert abs(lcu.delta[0, 0, 1] - 75.0) < 1e-9
    assert abs(lcu.delta[1, 2, 1] - 75.0) < 1e-9


def test_lcu_history_covers_entire_connected_graph():
    """Particle walk history must propagate across all connected nodes, not die in islands."""
    G = nx.path_graph(12)
    for n in G.nodes:
        G.nodes[n]["label"] = 0
    G.nodes[0]["label"] = 1
    G.nodes[11]["label"] = 2
    for u, v in G.edges:
        G.edges[u, v]["weight"] = 0.8
    lcu = LCU(
        n_classes=2,
        competition_level=1.0,
        max_iter=20,
        weighted_degree=True,
        record_history=True,
        max_history_frames=10,
    )
    lcu.fit_predict(G)
    assert len(lcu.history) >= 2
    # At t=0 only the 2 labeled sources are active
    assert sum(1 for c in lcu.history[0]["node_class"] if c > 0) == 2
    # At final iteration, all 12 nodes must be dominated (no isolated unreached islands)
    assert all(c > 0 for c in lcu.history[-1]["node_class"])
    assert all(e >= 110 for e in lcu.history[-1]["node_energy"])


def test_lcu_balanced_budget_equalizes_class_mass():
    G = nx.Graph()
    for i in range(5):
        G.add_node(i, label=1)
    G.add_node(5, label=0)
    G.add_node(6, label=2)
    for i in range(5):
        G.add_edge(i, 5, weight=0.5)
    G.add_edge(5, 6, weight=0.5)
    lcu = LCU(
        n_classes=2,
        competition_level=1.0,
        max_iter=15,
        weighted_degree=True,
        weighted_vote=True,
        balanced_budget=True,
    )
    lcu.fit_predict(G)
    assert abs(lcu.n[0].sum() - lcu.n[1].sum()) < lcu.n.sum() * 0.5


def test_lcu_boundary_attenuation_blocks_weak_edge_leak():
    G = nx.Graph()
    # Large class 1 cluster connected weakly (0.05) to class 2 region
    for i in range(4):
        G.add_node(i, label=1)
    G.add_node(4, label=0)
    G.add_node(5, label=0)
    G.add_node(6, label=2)
    for i in range(4):
        G.add_edge(i, 4, weight=0.95)
    G.add_edge(4, 5, weight=0.05)  # high-contrast boundary
    G.add_edge(5, 6, weight=0.95)
    lcu = LCU(
        n_classes=2,
        competition_level=1.0,
        max_iter=30,
        weighted_degree=True,
        weighted_vote=True,
        boundary_attenuation=1.0,
    )
    subs = lcu.fit_predict(G)
    G_pred = lcu.classify_vertexes(subs)
    assert G_pred.nodes[4]["label"] == 1
    assert G_pred.nodes[5]["label"] == 2


def test_lcu_vote_affinity_power_prefers_strong_interior_edge():
    G = nx.Graph()
    G.add_node(0, label=1)
    G.add_node(1, label=1)
    G.add_node(2, label=1)
    G.add_node(3, label=0)
    G.add_node(4, label=2)
    # 3 weak boundary edges to class 1, 1 strong interior edge to class 2
    G.add_edge(0, 3, weight=0.05)
    G.add_edge(1, 3, weight=0.05)
    G.add_edge(2, 3, weight=0.05)
    G.add_edge(3, 4, weight=0.95)
    lcu = LCU(
        n_classes=2,
        competition_level=1.0,
        max_iter=20,
        weighted_degree=True,
        weighted_vote=True,
        vote_affinity_power=1.0,
    )
    subs = lcu.fit_predict(G)
    G_pred = lcu.classify_vertexes(subs)
    assert G_pred.nodes[3]["label"] == 2


def test_lcu_classifies_far_regions_even_when_max_iter_below_diameter():
    """Vertices beyond max_iter hops must be classified via affinity propagation, not left 0 or defaulted to class 1."""
    G = nx.path_graph(20)
    for n in G.nodes:
        G.nodes[n]["label"] = 0
    G.nodes[0]["label"] = 1
    G.nodes[19]["label"] = 2
    for u, v in G.edges:
        # Weak boundary at edge (9, 10); strong edges inside each half
        G.edges[u, v]["weight"] = 1e-16 if (u, v) == (9, 10) else 0.95
    lcu = LCU(
        n_classes=2,
        competition_level=1.0,
        max_iter=4,  # much smaller than graph diameter (19)
        weighted_degree=True,
        weighted_vote=True,
    )
    subs = lcu.fit_predict(G)
    G_pred = lcu.classify_vertexes(subs)
    # Left half belongs to class 1, right half belongs to class 2 (none left unclassified or wrongly defaulted to 1)
    assert all(G_pred.nodes[i]["label"] == 1 for i in range(10))
    assert all(G_pred.nodes[i]["label"] == 2 for i in range(10, 20))
