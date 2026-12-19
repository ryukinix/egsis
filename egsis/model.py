from typing import Any, Dict, Callable, List, Optional

import numpy
import networkx
from loguru import logger

from egsis import complex_networks
from egsis import features
from egsis import lcu
from egsis import superpixels
from egsis import labeling


similarity_functions: Dict[str, Callable] = {
    "euclidian": features.euclidian_similarity,
    "euclidian_exp": features.euclidian_similarity_exp,
    "manhattan_exp": features.manhattan_similarity_exp,
    "manhattan_log": features.manhattan_similarity_log,
    "cosine": features.cosine_similarity,
}


class EGSIS:
    """
    [E]xploratory
    [G]raph-based
    [S]emi-supervised
    [I]mage
    [S]egmentation

    Notes
    -----

    Combines superpixels, complex networks and graph-based collective
    dynamics to solve a semi-supervised image segmentation challenge.

    Parameters
    ----------

    superpixel:
       - method: slic
       - segments
       - compactaness
       - gama

    complex networks:
       - network build method: superpixel neighbors

    feature extraction:
        - feature method: comatrix
        - crop image: True | False
        - erase_color
        - similarity function: euclidian | cosine

    labeled component unfolding:
        - competition_level
        - max_iter

    """

    def __init__(
        self,
        superpixel_method: superpixels.SuperpixelMethod = "felzenszwalb",
        superpixel_segments: int = 600,
        superpixel_sigma: float = 0.8,
        superpixel_compactness: float = 20,
        superpixel_slic_zero: bool = False,
        superpixel_watershed_compactness: float = 0.001,
        superpixel_felzenszwalb_scale: float = 60.0,
        superpixel_felzenszwalb_min_size: int = 30,
        feature_crop_image: bool = True,
        feature_erase_color: Optional[int] = None,
        feature_extraction: features.FeaturesMethods = "cielab_grad",
        feature_similarity: str = "adaptive_rbf",
        feature_rbf_scale: float = 0.5,
        feature_border_contrast_weight: bool = True,
        feature_border_scale: float = 0.5,
        network_build_method: str = "neighbors",
        lcu_competition_level: float = 1,
        lcu_max_iter: int = 100,
        lcu_weighted_degree: bool = True,
        lcu_weighted_vote: bool = True,
        lcu_balanced_budget: bool = True,
        lcu_boundary_attenuation: float = 1.0,
        lcu_vote_affinity_power: float = 0.0,
        lcu_record_history: bool = False,
        lcu_max_history_frames: int = 40,
    ):
        self.superpixel_method = superpixel_method
        self.superpixel_segments = superpixel_segments
        self.superpixel_sigma = superpixel_sigma
        self.superpixel_compactness = superpixel_compactness
        self.superpixel_slic_zero = superpixel_slic_zero
        self.superpixel_watershed_compactness = superpixel_watershed_compactness
        self.superpixel_felzenszwalb_scale = superpixel_felzenszwalb_scale
        self.superpixel_felzenszwalb_min_size = superpixel_felzenszwalb_min_size
        self.feature_extraction = feature_extraction
        self.feature_crop_image = feature_crop_image
        self.feature_erase_color = feature_erase_color
        self.feature_similarity_name = feature_similarity
        self.feature_similarity = (
            None
            if feature_similarity in ("adaptive_rbf", "self_tuning_rbf")
            else similarity_functions[feature_similarity]
        )
        self.feature_rbf_scale = feature_rbf_scale
        self.feature_border_contrast_weight = feature_border_contrast_weight
        self.feature_border_scale = feature_border_scale
        self.network_build_method = network_build_method
        self.lcu_competition_level = lcu_competition_level
        self.lcu_max_iter = lcu_max_iter
        self.lcu_weighted_degree = lcu_weighted_degree
        self.lcu_weighted_vote = lcu_weighted_vote
        self.lcu_balanced_budget = lcu_balanced_budget
        self.lcu_boundary_attenuation = lcu_boundary_attenuation
        self.lcu_vote_affinity_power = lcu_vote_affinity_power
        self.lcu_record_history = lcu_record_history
        self.lcu_max_history_frames = lcu_max_history_frames
        self.lcu_model: Optional[lcu.LabeledComponentUnfolding] = None
        self.particle_history: List[Dict[str, Any]] = []
        self.G: networkx.Graph
        self.sub_networks: List[networkx.Graph]
        self.segments: numpy.ndarray

    def build_superpixels(self, X) -> numpy.ndarray:
        return superpixels.build_superpixels(
            X,
            method=self.superpixel_method,
            n_segments=self.superpixel_segments,
            compactness=self.superpixel_compactness,
            sigma=self.superpixel_sigma,
            slic_zero=self.superpixel_slic_zero,
            watershed_compactness=self.superpixel_watershed_compactness,
            felzenszwalb_scale=self.superpixel_felzenszwalb_scale,
            felzenszwalb_min_size=self.superpixel_felzenszwalb_min_size,
        )

    def build_complex_network(
        self,
        X: numpy.ndarray,
        y: numpy.ndarray,
        segments: numpy.ndarray
    ) -> networkx.Graph:
        G = complex_networks.complex_network_from_segments(segments)
        complex_networks.compute_node_labels(
            graph=G,
            segments=segments,
            labels=y
        )
        logger.info("Complex networks: compute node labels finished.")
        complex_networks.compute_node_features(
            graph=G,
            img=X,
            segments=segments,
            feature_method=self.feature_extraction,
            crop_image=self.feature_crop_image,
            erase_color=self.feature_erase_color,
        )
        logger.info("Complex networks: feature extraction finished.")
        if self.feature_similarity_name == "adaptive_rbf":
            complex_networks.compute_edge_weights_adaptive_rbf(
                graph=G,
                rbf_scale=self.feature_rbf_scale,
            )
        elif self.feature_similarity_name == "self_tuning_rbf":
            complex_networks.compute_edge_weights_self_tuning_rbf(
                graph=G,
                rbf_scale=self.feature_rbf_scale,
            )
        else:
            complex_networks.compute_edge_weights(
                graph=G,
                similarity_function=self.feature_similarity,  # type: ignore
            )
        if self.feature_border_contrast_weight:
            complex_networks.apply_border_contrast_barrier(
                graph=G,
                img=X,
                segments=segments,
                border_scale=self.feature_border_scale,
            )
        logger.info("Complex networks: compute node weights finished.")
        return G

    def sub_networks_to_matrix(self, sub_networks: List[networkx.Graph]):
        # FIXME: this should return subnetworks and a auxiliar
        # function should generate a new y_pred matrix
        return sub_networks

    def fit_predict(self, X: numpy.ndarray, y: numpy.ndarray):
        """

        Parameters:
        ------------
        X : numpy.ndarray (shape=(n, m, 3))
             it's the image matrix with values being the pixel
             luminosity of each color channel of RGB
        y : numpy.ndarray (shape=(n, m))
             it's the label matrix with partial annotation, to be full
             filled every non-zero value it's a label, and zero it's
             an unlabeled pixel.
        Returns
        -------
        new y matrix with full filled labels.
        """
        logger.info("Run!")
        self.segments = self.build_superpixels(X)
        logger.info("Superpixels: finished.")
        self.G = self.build_complex_network(X, y, self.segments)
        logger.info("Complex networks: finished.")
        n_classes = len(numpy.unique(y)) - 1
        collective_dynamic = lcu.LabeledComponentUnfolding(
            competition_level=self.lcu_competition_level,
            max_iter=self.lcu_max_iter,
            n_classes=n_classes,
            weighted_degree=self.lcu_weighted_degree,
            weighted_vote=self.lcu_weighted_vote,
            balanced_budget=self.lcu_balanced_budget,
            boundary_attenuation=self.lcu_boundary_attenuation,
            vote_affinity_power=self.lcu_vote_affinity_power,
            record_history=self.lcu_record_history,
            max_history_frames=self.lcu_max_history_frames,
        )

        self.lcu_model = collective_dynamic
        self.sub_networks = collective_dynamic.fit_predict(self.G)
        self.particle_history = collective_dynamic.history
        self.G_pred = collective_dynamic.classify_vertexes(self.sub_networks)
        logger.info("Dynamic collective LCU: finished.")

        # FIXME: should return a matrix y with new labels
        return self.G_pred

    def fit_predict_segmentation_mask(self, X: numpy.ndarray, y: numpy.ndarray):
        G = self.fit_predict(X, y)
        superpixels_by_label = {}
        for node in G.nodes:
            label = G.nodes[node]["label"]
            superpixels_by_label[node] = label

        return labeling.create_segmentation_mask(self.segments, superpixels_by_label)
