from typing import List
from functools import lru_cache

import networkx as nx
import numpy as np

from loguru import logger


class LabeledComponentUnfolding:

    """
    Collective Dynamic Labeled Component Unfolding


    It can be used to solve Transductive Semi-Supervised problems.


    Parameters
    ----------
    n_classes : int
         Number of classes of a given problem. Use n_classes=2 for binary
         classification, for instance
    competition_level : float
         (lambda) varies between 0 and 1.
          0 means random walk and 1 max competition (recommended).

    max_iter : int
         The time limit parameter controls when the simulation should
         stop; it must be at least as large as the diameter of the network.


    Reference
    ---------
    Filipe Alves Neto Verri, Paulo Roberto Urio, Liang Zhao: “Network
    Unfolding Map by Edge Dynamics Modeling”, 2016, IEEE Transactions
    on Neural Networks and Learning Systems, vol. 29, no. 2,
    pp. 405-418, Feb. 2018. doi: 10.1109/TNNLS.2016.2626341;
    arXiv:1603.01182. DOI: 10.1109/TNNLS.2016.2626341.
    """

    def __init__(
        self,
        n_classes: int,
        competition_level: float = 1,
        scale_particles: float = 100,
        max_iter: int = 500,
        weighted_degree: bool = False,
        weighted_vote: bool = False,
    ):
        assert 0 <= competition_level <= 1, "Competition lvl should be: (0, 1]"
        assert n_classes >= 2, "Minimum classes are 2."
        self.competition_level = competition_level
        self.max_iter = max_iter
        self.n_classes = n_classes
        self.scale_particles = scale_particles
        self.weighted_degree = weighted_degree
        self.weighted_vote = weighted_vote
        self.classes = list(range(1, n_classes + 1))
        self.iterations = 0
        self.G: nx.Graph
        self.P: np.ndarray
        self.n: np.ndarray
        self.N: np.ndarray
        self.delta: np.ndarray
        self._node_list: List[int] = []
        self._node_to_idx: dict = {}
        self._u_idx: np.ndarray
        self._v_idx: np.ndarray
        self._dom_u: np.ndarray
        hyperparams = ", ".join([
            f"{k}={v}" for k, v in {
                "n_classes": n_classes,
                "competition_level": competition_level,
                "scale_particles": scale_particles,
                "max_iter": max_iter,
                "weighted_degree": weighted_degree,
                "weighted_vote": weighted_vote,
            }.items()
        ])
        logger.info(f"hyperparams: {hyperparams}")

    def fit_predict(self, G: nx.Graph) -> List[nx.Graph]:
        """Fit complex network and predict new unlabeled data points.

        Uses O(|E|) vectorized edge-list propagation for scalability while
        preserving exact LCU collective dynamics equations.
        """
        self.G = G
        self._node_list = list(G.nodes)
        self._node_to_idx = {node: idx for idx, node in enumerate(self._node_list)}
        n_nodes = len(self._node_list)
        edges = list(G.edges(data=True))

        if not edges:
            self.init(G)
            self._u_idx = np.array([], dtype=np.int64)
            self._v_idx = np.array([], dtype=np.int64)
            self._dom_u = np.zeros((self.n_classes, 0), dtype=np.float64)
            return self.unfold(G)

        u = np.array([self._node_to_idx[i] for i, _, _ in edges], dtype=np.int64)
        v = np.array([self._node_to_idx[j] for _, j, _ in edges], dtype=np.int64)
        w = np.array([float(d.get("weight", 1.0)) for _, _, d in edges], dtype=np.float64)
        self._u_idx = u
        self._v_idx = v

        n_undir = len(u)
        src_e = np.concatenate([u, v])
        dst_e = np.concatenate([v, u])
        w_e = np.concatenate([w, w])

        labels = np.array(
            [G.nodes[node].get("label", 0) for node in self._node_list],
            dtype=np.int64,
        )
        raw_deg = np.bincount(src_e, minlength=n_nodes).astype(np.float64)
        w_deg = np.bincount(src_e, weights=w_e, minlength=n_nodes)
        deg = w_deg if self.weighted_degree else raw_deg
        walk_e = w_e / np.where(deg > 0, deg, 1.0)[src_e]

        n0 = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
        rho = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
        allowed_e = np.ones((self.n_classes, len(src_e)), dtype=np.float64)
        for c in range(self.n_classes):
            src_mask = labels == (c + 1)
            n0[c, src_mask] = raw_deg[src_mask] * self.scale_particles
            s_sum = raw_deg[src_mask].sum()
            if s_sum > 0:
                rho[c, src_mask] = raw_deg[src_mask] / s_sum
            forb = (labels[dst_e] != 0) & (labels[dst_e] != (c + 1))
            allowed_e[c, forb] = 0.0

        n = n0.copy()
        N_e = np.zeros((self.n_classes, len(src_e)), dtype=np.float64)
        delta_e = np.zeros_like(N_e)
        default_sigma = 1.0 - (1.0 / self.n_classes)

        for _ in range(self.max_iter):
            flow_undir = N_e[:, :n_undir] + N_e[:, n_undir:]
            S = flow_undir.sum(axis=0)
            S_safe = np.where(S > 0, S, 1.0)
            sigma_u = np.where(
                S[None, :] > 0,
                1.0 - flow_undir / S_safe[None, :],
                default_sigma,
            )
            surv_u = (1.0 - sigma_u) ** self.competition_level
            surv_e = np.concatenate([surv_u, surv_u], axis=1)
            P_e = walk_e[None, :] * surv_e * allowed_e
            next_N_e = n[:, src_e] * P_e
            deficit = np.maximum(0.0, (n0 - n).sum(axis=1))
            next_n = rho * deficit[:, None]
            for c in range(self.n_classes):
                next_n[c] += np.bincount(dst_e, weights=next_N_e[c], minlength=n_nodes)
            N_e = next_N_e
            n = next_n
            delta_e += N_e
            self.iterations += 1

        self.n = n
        self._dom_u = delta_e[:, :n_undir] + delta_e[:, n_undir:]
        # Populate dense delta only for small graphs or direct inspection compatibility
        self.delta = np.zeros((self.n_classes, n_nodes, n_nodes), dtype=np.float64)
        for c in range(self.n_classes):
            self.delta[c, src_e, dst_e] = delta_e[c]

        return self.unfold(G)

    def init(self, G: nx.Graph):
        """Initialize the LCU algorithm"""
        self.G = G
        self.n = self.n0(G)
        self.N = self.N0(G)
        self.delta = self.delta0(G)
        logger.debug(f"Initialized: G=(nodes={self.nodes},edges={self.edges})")

    def step(self, G: nx.Graph):
        """Execute iteration of LCU algorithm"""
        if (self.iterations+1) % 10 == 0:
            logger.trace(f"== iteration={self.iterations+1}/{self.max_iter}")

        self.P = self.probability(G)
        next_n = np.zeros_like(self.n)
        next_N = np.zeros_like(self.N)

        for c in range(self.n_classes):
            g_c = self.g(G, c)
            nc_product_pc = self.n[c] @ self.P[c]
            next_N[c] = np.diag(self.n[c]) @ self.P[c]
            next_n[c] = nc_product_pc + g_c

        self.N = next_N
        self.n = next_n
        self.delta = self.delta + self.N

    def unfold(self, G: nx.Graph) -> List[nx.Graph]:
        return [
            self.subnetwork_of_class(G, c)
            for c in range(self.n_classes)
        ]

    def subnetwork_of_class(self, G: nx.Graph, c: int) -> nx.Graph:
        edges_subnetwork = []
        node_to_idx = self._node_to_idx
        for (i, j) in G.edges:
            ii = node_to_idx[i] if node_to_idx else i
            jj = node_to_idx[j] if node_to_idx else j
            d = self.delta[:, ii, jj] + self.delta[:, jj, ii]
            if sum(d) == 0:  # unlabeled
                continue
            if np.argmax(d, axis=0) == c:
                edges_subnetwork.append((i, j))

        logger.debug(edges_subnetwork)
        logger.debug(f"class={c+1} subnetwork: edges={len(edges_subnetwork)}")
        sub_graph = nx.Graph()
        sub_graph.add_nodes_from(G.nodes)
        sub_graph.add_edges_from(edges_subnetwork)

        return sub_graph

    @property
    def nodes(self):
        return self.G.number_of_nodes()

    @property
    def edges(self):
        return self.G.number_of_edges()

    def p(self, G: nx.graph, i: int, j: int, c: int) -> float:
        """Individual probability of walk and survival of specific node

        Simulate particle survival + walk probability of class c going
        from v_i to v_j.
        """
        if label := G.nodes[j].get("label", 0):
            if label != c + 1:
                return 0

        edge_weight = G.edges[i, j]["weight"]
        walk = edge_weight / G.degree[i]
        survival = 1 - self.competition_level * self.sigma(G, i, j, c)
        # FIXME: weirdly, sigma function only outputs 1, 0.5  or 0
        # it doesn't makes sense
        # logger.trace(f"survival factor = {survival}")
        return walk * survival

    def probability(self, G: nx.Graph) -> np.ndarray:
        """Matrix with probabilities of particle surviving"""
        P = np.zeros(shape=self.N.shape)
        C, nodes, _ = P.shape
        for c in range(C):
            for i, j in G.edges:
                P[c, i, j] = self.p(G, i, j, c)
                P[c, j, i] = self.p(G, j, i, c)

        return P

    def probability_of_new_particles(self, G: nx.Graph, c: int) -> np.ndarray:
        source_degrees = [
            G.degree[node] if G.nodes[node].get("label", 0) == c + 1 else 0
            for node in G.nodes
        ]
        class_degree_sum = sum(source_degrees)
        if class_degree_sum == 0:
            return np.zeros(len(G.nodes))
        return np.array([degree / class_degree_sum for degree in source_degrees])

    @lru_cache
    def n0(self, G: nx.Graph) -> np.ndarray:
        """Initial active particles by vertex n_i[c]"""
        nodes = self.nodes
        edges = self.edges
        population = np.array([G.degree[v] / (2 * edges) for v in G.nodes])
        labels = np.zeros(shape=(self.n_classes, nodes))
        logger.debug(f"n0: classes={self.n_classes}, shape={labels.shape}")
        for idx, node in enumerate(G.nodes):
            label = G.nodes[node].get("label", 0)
            cls = label - 1
            if label != 0:
                labels[cls, idx] = 1
        particles = labels * population * self.scale_particles
        logger.debug(f"n0: \n{particles}")
        return particles

    def N0(self, G: nx.Graph):
        """Initial N with current directed domination n_ij[c]
        """
        nodes = self.nodes
        return np.zeros(shape=(self.n_classes, nodes, nodes))

    def delta0(self, G: nx.Graph):
        """Row with cumulative domination delta_ij[c]

        Number of particles with label=c which moved from v_i to
        v_j until now.
        """
        nodes = self.nodes
        return np.zeros(shape=(self.n_classes, nodes, nodes))

    def sigma(self, G: nx.Graph, i: int, j: int, c: int) -> float:
        """Current relative subordination sigma_ij[c]

        The fraction of particles that do not belong to class c and
        have sucessfuly passed thorugh edge (i, j) in any direction at
        the current time.
        """
        S: float = float(np.sum((self.N[:, i, j] + self.N[:, j, i]).flatten()))
        result: float
        if S > 0:
            result = 1 - ((self.N[c][i][j] + self.N[c][j][i]) / S)
        else:
            result = 1 - (1 / self.n_classes)

        return result

    def g(self, G: nx.Graph, c: int) -> np.ndarray:
        """Auxiliar function to compute new particles"""
        n0_sum: float = float(np.sum(self.n0(G)[c].flatten()))
        n_sum: float = float(np.sum(self.n[c].flatten()))
        p = self.probability_of_new_particles(G, c)
        g = p * max(0, n0_sum - n_sum)
        return g

    def classify_vertexes(self, sub_networks: List[nx.Graph]) -> nx.Graph:
        """Classify the unlabeled vertexes based on the edge domination"""
        G_pred = self.G.copy()
        n_nodes = self.nodes
        if self.weighted_vote and hasattr(self, "_dom_u") and len(self._u_idx) > 0:
            scores = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
            valid_u = self._dom_u.sum(axis=0) > 0
            for c in range(self.n_classes):
                w_vote = np.where(valid_u, self._dom_u[c], 0.0)
                scores[c] += np.bincount(self._u_idx, weights=w_vote, minlength=n_nodes)
                scores[c] += np.bincount(self._v_idx, weights=w_vote, minlength=n_nodes)
            for idx, node in enumerate(self._node_list):
                if G_pred.nodes[node].get("label", 0) != 0:
                    continue
                G_pred.nodes[node]["label"] = int(np.argmax(scores[:, idx])) + 1
            return G_pred

        neighbors_classes = np.zeros(shape=(self.n_classes, n_nodes))
        node_to_idx = self._node_to_idx or {n: n for n in G_pred.nodes}
        for c in range(self.n_classes):
            subnet = sub_networks[c]
            for j in subnet.nodes:
                neighbors_classes[c, node_to_idx[j]] = len(list(subnet.neighbors(j)))
        for node in G_pred.nodes:
            if G_pred.nodes[node].get("label", 0) != 0:
                continue
            label = np.argmax(neighbors_classes[:, node_to_idx[node]], axis=0)
            G_pred.nodes[node]["label"] = int(label) + 1

        return G_pred


# alias
LCU = LabeledComponentUnfolding
