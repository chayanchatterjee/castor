"""Paper-consistent training targets and losses for CASTOR."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F

from castor_gw.models.castor import NUM_CLASSES


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _finite_real(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")
    return result


def _prediction_tensor(
    predictions: Mapping[str, torch.Tensor],
    name: str,
) -> torch.Tensor:
    if not isinstance(predictions, Mapping) or name not in predictions:
        raise ValueError(f"predictions must contain {name!r}.")
    value = predictions[name]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"predictions[{name!r}] must be a tensor.")
    return value


def _require_integer_tensor(value: torch.Tensor, name: str) -> None:
    if value.is_floating_point() or value.is_complex() or value.dtype == torch.bool:
        raise ValueError(f"{name} must use an integer dtype.")


class RegularizedBCELoss(nn.BCELoss):
    """Apply the paper's finite-probability transform before binary BCE.

    For each softmax probability ``p``, the transformed probability is
    ``epsilon + (1 - 2 * epsilon) * p``. This preserves the original CASTOR
    objective while preventing exact zero and one probabilities.
    """

    def __init__(self, *args, epsilon: float = 1e-6, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.epsilon = _finite_real(epsilon, "epsilon")
        if not 0.0 <= self.epsilon < 0.5:
            raise ValueError("epsilon must satisfy 0 <= epsilon < 0.5.")
        self.probability_scale = 1.0 - NUM_CLASSES * self.epsilon

    def forward(
        self,
        inputs: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Return BCE after constraining probabilities away from 0 and 1."""
        if inputs.shape != target.shape:
            raise ValueError("inputs and target must have identical shapes.")
        if inputs.ndim == 0 or inputs.shape[-1] != NUM_CLASSES:
            raise ValueError("inputs must end in the two-class dimension.")

        transformed = self.epsilon + self.probability_scale * inputs
        return super().forward(transformed, target)


class SignalVsNoiseLoss(nn.Module):
    """Classify each detector output using paper-order signal/noise logits."""

    def __init__(self, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.bce = RegularizedBCELoss(epsilon=epsilon)

    def forward(
        self,
        predictions: Mapping[str, torch.Tensor],
        class_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return classification loss and scalar training metrics."""
        logits = _prediction_tensor(predictions, "class_logits")
        if logits.ndim != 3 or logits.shape[-1] != NUM_CLASSES:
            raise ValueError(
                "class_logits must have shape (batch, detectors, 2)."
            )
        if not isinstance(class_idx, torch.Tensor):
            raise TypeError("class_idx must be a tensor.")
        if tuple(class_idx.shape) != tuple(logits.shape[:2]):
            raise ValueError(
                "class_idx must match the batch and detector dimensions."
            )
        _require_integer_tensor(class_idx, "class_idx")
        if class_idx.numel() and not bool(
            ((class_idx == 0) | (class_idx == 1)).all().item()
        ):
            raise ValueError("class_idx values must be 0 or 1.")

        probabilities = torch.softmax(logits, dim=-1)
        targets = F.one_hot(
            class_idx.to(device=logits.device, dtype=torch.long),
            num_classes=NUM_CLASSES,
        ).to(dtype=probabilities.dtype)
        loss = self.bce(probabilities, targets)
        scalar = float(loss.detach().cpu())
        return loss, {"total": scalar, "cls": scalar}


def estimate_merger_tokens(
    clean: torch.Tensor,
    n_tokens: int,
    smooth_kernel: int = 5,
) -> torch.Tensor:
    """Map clean waveform power peaks to per-detector token indices.

    All-zero detector rows return ``-1``, the sentinel for no signal.
    """
    n_tokens = _positive_integer(n_tokens, "n_tokens")
    smooth_kernel = _positive_integer(smooth_kernel, "smooth_kernel")
    if smooth_kernel % 2 == 0:
        raise ValueError("smooth_kernel must be odd so sequence length is preserved.")
    if not isinstance(clean, torch.Tensor) or clean.ndim != 3:
        raise ValueError("clean must have shape (batch, detectors, samples).")
    if not clean.is_floating_point():
        raise ValueError("clean must use a floating-point dtype.")
    batch, detectors, samples = clean.shape
    if batch == 0 or detectors == 0 or samples == 0:
        raise ValueError("clean dimensions must all be non-empty.")

    power = clean.reshape(batch * detectors, 1, samples).square()
    if smooth_kernel > 1:
        power = F.avg_pool1d(
            power,
            kernel_size=smooth_kernel,
            stride=1,
            padding=smooth_kernel // 2,
        )

    effective_length = power.shape[-1]
    peak = power.squeeze(1).argmax(dim=-1).float()
    token = torch.floor(peak * n_tokens / effective_length).long()
    token = token.clamp(0, n_tokens - 1).reshape(batch, detectors)
    present = clean.abs().amax(dim=-1) > 0
    return torch.where(present, token, torch.full_like(token, -1))


def build_frame_target(
    merger_token: torch.Tensor,
    n_tokens: int,
    sigma_tokens: float = 1.5,
) -> torch.Tensor:
    """Build truncated Gaussian frame targets from merger-token indices."""
    n_tokens = _positive_integer(n_tokens, "n_tokens")
    sigma_tokens = _finite_real(sigma_tokens, "sigma_tokens")
    if sigma_tokens <= 0.0:
        raise ValueError("sigma_tokens must be positive.")
    if not isinstance(merger_token, torch.Tensor) or merger_token.ndim != 2:
        raise ValueError("merger_token must have shape (batch, detectors).")
    _require_integer_tensor(merger_token, "merger_token")
    if merger_token.numel() and not bool(
        ((merger_token >= -1) & (merger_token < n_tokens)).all().item()
    ):
        raise ValueError(
            "merger_token values must be -1 or valid token indices."
        )

    positions = torch.arange(
        n_tokens,
        device=merger_token.device,
        dtype=torch.float32,
    ).view(1, 1, n_tokens)
    peaks = merger_token.float().unsqueeze(-1)
    target = torch.exp(
        -((positions - peaks) ** 2) / (2.0 * sigma_tokens**2)
    )
    return target * (merger_token >= 0).float().unsqueeze(-1)


class FrameLoss(nn.Module):
    """Supervise the per-token frame head with weighted binary BCE."""

    def __init__(
        self,
        n_tokens: int,
        sigma_tokens: float = 1.5,
        weight: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_tokens = _positive_integer(n_tokens, "n_tokens")
        self.sigma_tokens = _finite_real(sigma_tokens, "sigma_tokens")
        if self.sigma_tokens <= 0.0:
            raise ValueError("sigma_tokens must be positive.")
        self.weight = _finite_real(weight, "weight")
        if self.weight < 0.0:
            raise ValueError("weight must be non-negative.")
        self.bce = nn.BCEWithLogitsLoss()

    def forward(
        self,
        predictions: Mapping[str, torch.Tensor],
        merger_token: torch.Tensor,
    ) -> torch.Tensor:
        """Return weighted frame-localization loss."""
        logits = _prediction_tensor(predictions, "frame_logits")
        if logits.ndim != 3 or logits.shape[-1] != self.n_tokens:
            raise ValueError(
                "frame_logits must have shape "
                f"(batch, detectors, {self.n_tokens})."
            )
        if not isinstance(merger_token, torch.Tensor) or tuple(
            merger_token.shape
        ) != tuple(logits.shape[:2]):
            raise ValueError(
                "merger_token must match the batch and detector dimensions."
            )
        target = build_frame_target(
            merger_token,
            self.n_tokens,
            self.sigma_tokens,
        )
        return self.weight * self.bce(logits, target)


class CastorLoss(nn.Module):
    """Combine CASTOR classification and frame-localization objectives."""

    def __init__(
        self,
        n_tokens: int,
        epsilon: float = 1e-6,
        frame_sigma_tokens: float = 1.5,
        frame_weight: float = 0.3,
    ) -> None:
        super().__init__()
        self.classification = SignalVsNoiseLoss(epsilon=epsilon)
        self.frame = FrameLoss(
            n_tokens=n_tokens,
            sigma_tokens=frame_sigma_tokens,
            weight=frame_weight,
        )

    def forward(
        self,
        predictions: Mapping[str, torch.Tensor],
        class_idx: torch.Tensor,
        merger_token: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return the summed joint loss and detached scalar components."""
        class_loss, _ = self.classification(predictions, class_idx)
        frame_loss = self.frame(predictions, merger_token)
        total = class_loss + frame_loss
        return total, {
            "total": float(total.detach().cpu()),
            "cls": float(class_loss.detach().cpu()),
            "frame": float(frame_loss.detach().cpu()),
        }
