"""Exponential-moving-average state management for CASTOR training."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn


class ExponentialMovingAverage:
    """Track moving averages of a model's trainable parameters."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.999,
    ) -> None:
        if isinstance(decay, bool):
            raise TypeError("EMA decay must be a real number.")

        self.decay = float(decay)
        if not math.isfinite(self.decay) or not 0.0 <= self.decay < 1.0:
            raise ValueError("EMA decay must satisfy 0 <= decay < 1.")

        self.shadow = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow parameters from the current model parameters."""
        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        if trainable.keys() != self.shadow.keys():
            missing = sorted(self.shadow.keys() - trainable.keys())
            unexpected = sorted(trainable.keys() - self.shadow.keys())
            raise KeyError(
                "Model trainable parameters differ from EMA state; "
                f"missing={missing}, unexpected={unexpected}."
            )

        for name, parameter in trainable.items():
            shadow = self.shadow[name]
            if shadow.shape != parameter.shape:
                raise ValueError(
                    f"EMA parameter {name!r} shape differs from the model."
                )
            shadow.mul_(self.decay).add_(
                parameter.detach(),
                alpha=1.0 - self.decay,
            )

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """Copy shadow values into matching trainable model parameters."""
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name not in self.shadow:
                raise KeyError(
                    f"EMA state is missing trainable parameter {name!r}."
                )

            shadow = self.shadow[name]
            if shadow.shape != parameter.shape:
                raise ValueError(
                    f"EMA parameter {name!r} shape differs from the model."
                )
            parameter.copy_(shadow)

    def model_state_dict(
        self,
        model: nn.Module,
    ) -> dict[str, Any]:
        """Return a complete model state with EMA trainable parameters."""
        state = {
            name: value.detach().clone()
            for name, value in model.state_dict().items()
        }

        for name, value in self.shadow.items():
            if name not in state:
                raise KeyError(
                    f"Model state has no EMA parameter {name!r}."
                )
            state[name] = value.detach().clone()

        return state

    def load_model_state_dict(
        self,
        model: nn.Module,
        state: Mapping[str, Any],
    ) -> None:
        """Restore shadow parameters from a complete model state."""
        restored: dict[str, torch.Tensor] = {}

        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name not in state:
                raise KeyError(
                    f"EMA model state is missing parameter {name!r}."
                )

            value = state[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"EMA parameter {name!r} must be a tensor."
                )
            if value.shape != parameter.shape:
                raise ValueError(
                    f"EMA parameter {name!r} has shape {tuple(value.shape)}; "
                    f"expected shape {tuple(parameter.shape)}."
                )

            restored[name] = value.detach().to(
                device=parameter.device,
                dtype=parameter.dtype,
            ).clone()

        self.shadow = restored


__all__ = ["ExponentialMovingAverage"]
