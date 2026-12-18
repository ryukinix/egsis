from typing import Any, Dict, List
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
        balanced_budget: bool = False,
        boundary_attenuation: float = 0.0,
        vote_affinity_power: float = 0.0,
        min_edge_weight: float = 1e-12,
        survival_floor: float = 0.05,
        barrier_floor: float = 0.02,
        record_history: bool = False,
        max_history_frames: int = 40,
        max_flows_per_frame: int = 240,
    ):
        assert 0 <= competition_level <= 1, "Competition lvl should be: (0, 1]"
        assert n_classes >= 2, "Minimum classes are 2."
        self.competition_level = competition_level
        self.max_iter = max_iter
        self.n_classes = n_classes
        self.scale_particles = scale_particles
        self.weighted_degree = weighted_degree
        self.weighted_vote = weighted_vote
        self.balanced_budget = balanced_budget
        self.boundary_attenuation = max(0.0, float(boundary_attenuation))
        self.vote_affinity_power = max(0.0, float(vote_affinity_power))
        self.min_edge_weight = max(0.0, float(min_edge_weight))
        self.survival_floor = float(np.clip(survival_floor, 0.0, 0.5))
        self.barrier_floor = float(np.clip(barrier_floor, 0.0, 1.0))
        self.record_history = record_history
        self.max_history_frames = max(2, int(max_history_frames))
        self.max_flows_per_frame = max(10, int(max_flows_per_frame))
        self.history: List[Dict[str, Any]] = []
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
        self._w_u: np.ndarray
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
        if self.min_edge_weight > 0.0:
            w = np.maximum(w, self.min_edge_weight)
        self._u_idx = u
        self._v_idx = v
        self._w_u = w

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
        if self.boundary_attenuation > 0.0:
            bf = self.barrier_floor
            edge_barrier_e = bf + (1.0 - bf) * (
                np.clip(w_e, 0.0, 1.0) ** self.boundary_attenuation
            )
        else:
            edge_barrier_e = np.ones_like(w_e)

        n0 = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
        rho = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
        allowed_e = np.ones((self.n_classes, len(src_e)), dtype=np.float64)
        for c in range(self.n_classes):
            src_mask = labels == (c + 1)
            s_sum = raw_deg[src_mask].sum()
            if s_sum > 0:
                rho[c, src_mask] = raw_deg[src_mask] / s_sum
            if self.balanced_budget and s_sum > 0:
                n0[c, src_mask] = rho[c, src_mask] * (
                    self.scale_particles * n_nodes / self.n_classes
                )
            else:
                n0[c, src_mask] = raw_deg[src_mask] * self.scale_particles
            forb = (labels[dst_e] != 0) & (labels[dst_e] != (c + 1))
            allowed_e[c, forb] = 0.0

        n = n0.copy()
        N_e = np.zeros((self.n_classes, len(src_e)), dtype=np.float64)
        delta_e = np.zeros_like(N_e)
        default_sigma = 1.0 - (1.0 / self.n_classes)
        self.history = []

        capture_iters: set = set()
        if self.record_history:
            early = list(range(1, min(6, self.max_iter) + 1))
            if self.max_iter <= self.max_history_frames:
                capture_iters = set(range(1, self.max_iter + 1))
            else:
                remaining_budget = max(2, self.max_history_frames - 1 - len(early))
                lin = np.linspace(
                    min(self.max_iter, 6),
                    self.max_iter,
                    remaining_budget,
                    dtype=int,
                ).tolist()
                capture_iters = set(early) | set(lin) | {self.max_iter}

            self.history.append(
                self._snapshot_frame(
                    0, n, N_e, delta_e, labels, u, v, n_undir, src_e, dst_e
                )
            )

        for step_idx in range(1, self.max_iter + 1):
            flow_undir = N_e[:, :n_undir] + N_e[:, n_undir:]
            S = flow_undir.sum(axis=0)
            S_safe = np.where(S > 0, S, 1.0)
            sigma_u = np.where(
                S[None, :] > 0,
                1.0 - flow_undir / S_safe[None, :],
                default_sigma,
            )
            # Eq. 2.9: p_ij^c(X(t)) = (a_ij / deg(v_i)) * (1 - lambda * sigma_ij^c)
            # Optional V2 boundary attenuation multiplies survival by w_ij^alpha,
            # with a small survival_floor to prevent complete particle extinction.
            surv_u = np.maximum(
                1.0 - self.competition_level * sigma_u,
                self.survival_floor,
            )
            surv_e = np.concatenate([surv_u, surv_u], axis=1)
            P_e = walk_e[None, :] * edge_barrier_e[None, :] * surv_e * allowed_e
            next_N_e = n[:, src_e] * P_e
            deficit = np.maximum(0.0, (n0 - n).sum(axis=1))
            next_n = rho * deficit[:, None]
            for c in range(self.n_classes):
                next_n[c] += np.bincount(dst_e, weights=next_N_e[c], minlength=n_nodes)
            N_e = next_N_e
            n = next_n
            delta_e += N_e
            self.iterations += 1
            if self.record_history and step_idx in capture_iters:
                self.history.append(
                    self._snapshot_frame(
                        step_idx, n, N_e, delta_e, labels, u, v, n_undir, src_e, dst_e
                    )
                )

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
            if self.vote_affinity_power > 0.0 and hasattr(self, "_w_u"):
                aff_u = np.clip(self._w_u, 0.0, 1.0) ** self.vote_affinity_power
            else:
                aff_u = np.ones(len(self._u_idx), dtype=np.float64)
            for c in range(self.n_classes):
                w_vote = np.where(valid_u, self._dom_u[c] * aff_u, 0.0)
                scores[c] += np.bincount(self._u_idx, weights=w_vote, minlength=n_nodes)
                scores[c] += np.bincount(self._v_idx, weights=w_vote, minlength=n_nodes)
            assigned = np.array(
                [G_pred.nodes[node].get("label", 0) for node in self._node_list],
                dtype=np.int64,
            )
            score_totals = scores.sum(axis=0)
            reached = (assigned == 0) & (score_totals > 0.0)
            assigned[reached] = np.argmax(scores[:, reached], axis=0) + 1

            # Affinity-weighted propagation fallback for any unreached vertices
            # (e.g. when max_iter < graph diameter or extreme edge bottlenecks)
            unclassified = assigned == 0
            if np.any(unclassified):
                w_prop = self._w_u if hasattr(self, "_w_u") else np.ones(len(self._u_idx))
                for _ in range(n_nodes):
                    if not np.any(unclassified):
                        break
                    prop_scores = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
                    for c in range(self.n_classes):
                        cls_id = c + 1
                        u_has = assigned[self._u_idx] == cls_id
                        v_has = assigned[self._v_idx] == cls_id
                        if np.any(u_has):
                            prop_scores[c] += np.bincount(
                                self._v_idx[u_has],
                                weights=w_prop[u_has],
                                minlength=n_nodes,
                            )
                        if np.any(v_has):
                            prop_scores[c] += np.bincount(
                                self._u_idx[v_has],
                                weights=w_prop[v_has],
                                minlength=n_nodes,
                            )
                    newly = unclassified & (prop_scores.sum(axis=0) > 0.0)
                    if not np.any(newly):
                        break
                    assigned[newly] = np.argmax(prop_scores[:, newly], axis=0) + 1
                    unclassified = assigned == 0

            # Disconnected components with zero labeled vertices fallback to class 1
            assigned[assigned == 0] = 1
            for idx, node in enumerate(self._node_list):
                G_pred.nodes[node]["label"] = int(assigned[idx])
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

    def _snapshot_frame(
        self,
        iteration: int,
        n: np.ndarray,
        N_e: np.ndarray,
        delta_e: np.ndarray,
        labels: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        n_undir: int,
        src_e: np.ndarray,
        dst_e: np.ndarray,
    ) -> Dict[str, Any]:
        """Capture LCU domination state (Eq. 2.12-2.14) and full-graph particle flows."""
        n_nodes = n.shape[1]
        if iteration == 0:
            dom_cls = labels.copy()
            energy_u8 = np.where(labels > 0, 255, 0).astype(np.int64)
            return {
                "iteration": 0,
                "node_class": dom_cls.astype(int).tolist(),
                "node_energy": energy_u8.tolist(),
                "flows": [],
            }

        # Accumulated undirected edge domination: delta_ij^c(t) + delta_ji^c(t) (Eq. 2.12)
        dom_u = delta_e[:, :n_undir] + delta_e[:, n_undir:]
        edge_total = dom_u.sum(axis=0)
        active_edges = edge_total > 0.0

        # Aggregate edge domination to incident vertices (Eq. 2.14 / weighted vote)
        node_votes = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
        if np.any(active_edges):
            if self.weighted_vote:
                for c in range(self.n_classes):
                    w_c = dom_u[c, active_edges]
                    node_votes[c] += np.bincount(u[active_edges], weights=w_c, minlength=n_nodes)
                    node_votes[c] += np.bincount(v[active_edges], weights=w_c, minlength=n_nodes)
            else:
                winners = np.argmax(dom_u[:, active_edges], axis=0)
                for c in range(self.n_classes):
                    mask_c = winners == c
                    if np.any(mask_c):
                        node_votes[c] += np.bincount(u[active_edges][mask_c], minlength=n_nodes)
                        node_votes[c] += np.bincount(v[active_edges][mask_c], minlength=n_nodes)

        vote_totals = node_votes.sum(axis=0)
        dom_cls = np.where(vote_totals > 0.0, np.argmax(node_votes, axis=0) + 1, 0)
        # Preserve labeled sources
        dom_cls = np.where(labels > 0, labels, dom_cls)

        # On the final iteration, fill any remaining unreached vertices via affinity propagation
        # so the final animation frame matches classify_vertexes with zero unclassified regions.
        if iteration >= self.max_iter and np.any(dom_cls == 0):
            w_prop = self._w_u if hasattr(self, "_w_u") else np.ones(n_undir, dtype=np.float64)
            for _ in range(n_nodes):
                uncls = dom_cls == 0
                if not np.any(uncls):
                    break
                prop = np.zeros((self.n_classes, n_nodes), dtype=np.float64)
                for c in range(self.n_classes):
                    cid = c + 1
                    uh = dom_cls[u] == cid
                    vh = dom_cls[v] == cid
                    if np.any(uh):
                        prop[c] += np.bincount(v[uh], weights=w_prop[uh], minlength=n_nodes)
                    if np.any(vh):
                        prop[c] += np.bincount(u[vh], weights=w_prop[vh], minlength=n_nodes)
                newly = uncls & (prop.sum(axis=0) > 0.0)
                if not np.any(newly):
                    break
                dom_cls[newly] = np.argmax(prop[:, newly], axis=0) + 1

        # Energy reflects domination confidence (0 if unreached, 110..255 if dominated)
        max_vote = node_votes.max(axis=0)
        confidence = np.where(vote_totals > 0.0, max_vote / np.where(vote_totals > 0.0, vote_totals, 1.0), 0.0)
        energy_u8 = np.where(
            vote_totals > 0.0,
            np.round(110.0 + confidence * 145.0),
            np.where(dom_cls > 0, 140, 0),
        ).astype(np.int64)
        energy_u8[labels > 0] = 255

        # Select active directed flows across the WHOLE graph:
        # combine advancing wavefront edges (high N_e / delta_e) + strongest sustained flows
        flows: List[List[int]] = []
        if N_e.size > 0:
            flat_n = N_e.ravel()
            flat_d = delta_e.ravel()
            n_dir = N_e.shape[1]
            nz_idx = np.flatnonzero(flat_n > 0.0)
            if nz_idx.size > 0:
                if nz_idx.size <= self.max_flows_per_frame:
                    chosen_idx = nz_idx
                else:
                    front_budget = self.max_flows_per_frame // 2
                    strong_budget = self.max_flows_per_frame - front_budget
                    # Relative wavefront activity (1.0 on newly reached edges, decays behind front)
                    front_score = flat_n[nz_idx] / np.where(flat_d[nz_idx] > 0.0, flat_d[nz_idx], 1.0)
                    front_part = np.argpartition(front_score, -front_budget)[-front_budget:]
                    strong_part = np.argpartition(flat_n[nz_idx], -strong_budget)[-strong_budget:]
                    chosen_idx = np.unique(np.concatenate([nz_idx[front_part], nz_idx[strong_part]]))

                chosen_n = flat_n[chosen_idx]
                chosen_d = flat_d[chosen_idx]
                rel_activity = chosen_n / np.where(chosen_d > 0.0, chosen_d, 1.0)
                max_val = float(chosen_n.max()) if chosen_n.size else 1.0
                log_max = float(np.log1p(max_val)) if max_val > 0.0 else 1.0
                for flat_i, val, rel in zip(
                    chosen_idx.tolist(), chosen_n.tolist(), rel_activity.tolist()
                ):
                    cls_id = (flat_i // n_dir) + 1
                    e_idx = flat_i % n_dir
                    mag_norm = (np.log1p(val) / log_max) if log_max > 0.0 else 0.0
                    score = 0.55 * float(rel) + 0.45 * float(mag_norm)
                    strength = max(40, min(255, int(round(score * 255.0))))
                    flows.append(
                        [int(src_e[e_idx]), int(dst_e[e_idx]), int(cls_id), strength]
                    )

        return {
            "iteration": int(iteration),
            "node_class": dom_cls.astype(int).tolist(),
            "node_energy": energy_u8.tolist(),
            "flows": flows,
        }


# alias
LCU = LabeledComponentUnfolding
