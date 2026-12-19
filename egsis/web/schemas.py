from typing import List, Literal, Optional

from pydantic import BaseModel, Field


SuperpixelMethodLiteral = Literal["felzenszwalb", "slic", "slico", "watershed"]
FeatureMethodLiteral = Literal["cielab_grad", "comatrix", "gabor"]
SimilarityLiteral = Literal[
    "adaptive_rbf",
    "euclidian_exp",
    "euclidian",
    "manhattan_log",
    "manhattan_exp",
    "cosine",
]


class SuperpixelParams(BaseModel):
    superpixel_method: SuperpixelMethodLiteral = "felzenszwalb"
    superpixel_segments: int = Field(default=600, ge=10, le=2000)
    superpixel_sigma: float = Field(default=0.8, ge=0.0, le=5.0)
    superpixel_compactness: float = Field(default=20.0, ge=0.1, le=100.0)
    superpixel_slic_zero: bool = False
    superpixel_watershed_compactness: float = Field(default=0.001, ge=0.0, le=0.1)
    superpixel_felzenszwalb_scale: float = Field(default=60.0, ge=5.0, le=500.0)
    superpixel_felzenszwalb_min_size: int = Field(default=30, ge=5, le=500)


class SegmentationParams(SuperpixelParams):
    feature_extraction: FeatureMethodLiteral = "cielab_grad"
    feature_similarity: SimilarityLiteral = "adaptive_rbf"
    feature_rbf_scale: float = Field(default=0.5, ge=0.05, le=5.0)
    feature_border_contrast_weight: bool = True
    feature_border_scale: float = Field(default=0.5, ge=0.05, le=5.0)
    lcu_competition_level: float = Field(default=1.0, ge=0.0, le=1.0)
    lcu_max_iter: int = Field(default=100, ge=1, le=500)
    lcu_weighted_degree: bool = True
    lcu_weighted_vote: bool = True
    lcu_balanced_budget: bool = True
    lcu_boundary_attenuation: float = Field(default=1.0, ge=0.0, le=3.0)
    record_history: bool = False
    max_history_frames: int = Field(default=36, ge=5, le=120)


class ParticleFrame(BaseModel):
    iteration: int
    node_class: List[int]
    node_energy: List[int]
    flows: List[List[int]]


class ParticleWalkData(BaseModel):
    centroids: List[List[int]]
    edges: List[List[int]]
    segments_png_b64: str
    max_iter: int
    frames: List[ParticleFrame]


class SampleInfo(BaseModel):
    id: str
    name: str
    width: int
    height: int


class SuperpixelsResponse(BaseModel):
    width: int
    height: int
    n_superpixels: int
    elapsed_ms: float
    superpixels_png_b64: str


class SegmentResponse(BaseModel):
    width: int
    height: int
    n_superpixels: int
    classes: List[int]
    elapsed_ms: float
    mask_png_b64: str
    superpixels_png_b64: str
    particle_walk: Optional[ParticleWalkData] = None
