"""Shared model-ready batch contracts."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Model-ready strain and supervision from any training source."""

    strain: torch.Tensor
    class_idx: torch.Tensor
    merger_token: torch.Tensor
    source: str
