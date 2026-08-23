"""Dataset and batch-preparation utilities for CASTOR."""

from castor_gw.data.batches import TrainingBatch
from castor_gw.data.loaders import PregeneratedLoaderFactory
from castor_gw.data.pregenerated import (
    PREGENERATED_SCALE,
    PregeneratedPairDataset,
    PreparedPregeneratedBatch,
    center_crop_or_pad_array,
    center_crop_or_pad_tensor,
    prepare_pregenerated_batch,
)

__all__ = [
    "PREGENERATED_SCALE",
    "PregeneratedLoaderFactory",
    "PregeneratedPairDataset",
    "PreparedPregeneratedBatch",
    "TrainingBatch",
    "center_crop_or_pad_array",
    "center_crop_or_pad_tensor",
    "prepare_pregenerated_batch",
]
