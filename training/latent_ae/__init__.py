"""Latent Auto-Encoder Transformer for video motion continuity & 3D depth."""

from .model import (
    DetectionDepthUncertaintyHead,
    LatentAutoEncoderTransformer,
    RecurrentLatentGate,
    TaskDecoupledHead,
    TimeDeltaEmbedding,
)
from .losses import (
    LatentAELoss,
    compute_motion_weights,
    depth_reconstruction_loss,
    masked_latent_recon_loss,
    motion_weighted_temporal_loss,
)
from .dataset import (
    StaircaseVideoDataset,
    SyntheticRaySequenceDataset,
    strict_video_split,
)

__all__ = [
    "LatentAutoEncoderTransformer",
    "RecurrentLatentGate",
    "TaskDecoupledHead",
    "TimeDeltaEmbedding",
    "LatentAELoss",
    "compute_motion_weights",
    "depth_reconstruction_loss",
    "masked_latent_recon_loss",
    "motion_weighted_temporal_loss",
    "StaircaseVideoDataset",
    "SyntheticRaySequenceDataset",
    "strict_video_split",
]
