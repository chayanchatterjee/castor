"""Training-source curricula for CASTOR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real

import torch


@dataclass(frozen=True, slots=True)
class LinearPregeneratedCurriculum:
    """Linearly ramp the probability of drawing a pregenerated batch."""

    start: float = 0.1
    end: float = 0.3
    ramp_epochs: int = 100
    enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("start", "end"):
            value = getattr(self, name)
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"{name} must be a finite probability.")
        if (
            not isinstance(self.ramp_epochs, Integral)
            or isinstance(self.ramp_epochs, bool)
            or self.ramp_epochs < 0
        ):
            raise ValueError("ramp_epochs must be a non-negative integer.")

    def probability(self, epoch: int) -> float:
        """Return the pregenerated-batch probability for a zero-based epoch."""
        if (
            not isinstance(epoch, Integral)
            or isinstance(epoch, bool)
            or epoch < 0
        ):
            raise ValueError("epoch must be a non-negative integer.")
        if not self.enabled:
            return 0.0
        if self.ramp_epochs == 0:
            return float(self.end)
        fraction = min(1.0, int(epoch) / self.ramp_epochs)
        return float(self.start + (self.end - self.start) * fraction)

    def choose_pregenerated(self, epoch: int) -> bool:
        """Draw one source decision from PyTorch's checkpointed global RNG."""
        if not self.enabled:
            return False
        return bool(float(torch.rand(())) < self.probability(epoch))

    def to_dict(self) -> dict[str, int | float | bool]:
        """Return the checkpoint provenance representation."""
        return {
            "start": float(self.start),
            "end": float(self.end),
            "ramp_epochs": int(self.ramp_epochs),
            "enabled": bool(self.enabled),
        }
