"""Training utilities for CASTOR."""

from __future__ import annotations

from typing import Any

from castor_gw.training.curriculum import LinearPregeneratedCurriculum
from castor_gw.training.ema import ExponentialMovingAverage
from castor_gw.training.losses import (
    CastorLoss,
    FrameLoss,
    RegularizedBCELoss,
    SignalVsNoiseLoss,
    build_frame_target,
    estimate_merger_tokens,
)

__all__ = [
    "CastorLoss",
    "CastorTrainer",
    "ExponentialMovingAverage",
    "FrameLoss",
    "LinearPregeneratedCurriculum",
    "RegularizedBCELoss",
    "SignalVsNoiseLoss",
    "TrainerConfig",
    "TrainingBatch",
    "build_frame_target",
    "estimate_merger_tokens",
]


def __getattr__(name: str) -> Any:
    """Load the integrated trainer lazily to avoid data/training cycles."""
    if name in {"CastorTrainer", "TrainerConfig", "TrainingBatch"}:
        from castor_gw.data.batches import TrainingBatch
        from castor_gw.training.trainer import (
            CastorTrainer,
            TrainerConfig,
        )

        exports = {
            "CastorTrainer": CastorTrainer,
            "TrainerConfig": TrainerConfig,
            "TrainingBatch": TrainingBatch,
        }
        return exports[name]
    raise AttributeError(name)
