"""Ranking statistics used by CASTOR training and inference."""

from __future__ import annotations

import numpy as np
import torch


def _validate_binary_logits(shape: tuple[int, ...]) -> None:
    """Require the paper-consistent signal/noise class dimension."""
    if not shape or shape[-1] != 2:
        raise ValueError(
            "CASTOR ranking statistics require exactly two logits: "
            "signal followed by noise."
        )


def signal_log_odds_from_logits_torch(
    logits: torch.Tensor,
) -> torch.Tensor:
    """Return the signal-versus-noise log-odds from binary logits.

    The class ordering is ``[signal, noise]``. For two classes, the
    numerically stable log-odds reduce exactly to the difference between
    the signal and noise logits.
    """
    _validate_binary_logits(tuple(logits.shape))
    return logits[..., 0] - logits[..., 1]


def signal_log_odds_from_logits_numpy(
    logits: np.ndarray,
) -> np.ndarray:
    """NumPy equivalent of :func:`signal_log_odds_from_logits_torch`."""
    logits = np.asarray(logits)
    _validate_binary_logits(logits.shape)

    return (logits[..., 0] - logits[..., 1]).astype(
        np.float32,
        copy=False,
    )


def combined_statistic_torch(
    s_h: torch.Tensor,
    s_l: torch.Tensor,
) -> torch.Tensor:
    """Combine Hanford and Livingston log-odds in stable log space.

    The statistic is

    ``log(exp(s_h) + exp(s_l) + exp(s_h + s_l))``.
    """
    return torch.logaddexp(
        torch.logaddexp(s_h, s_l),
        s_h + s_l,
    )


def combined_statistic_numpy(
    s_h: np.ndarray,
    s_l: np.ndarray,
) -> np.ndarray:
    """NumPy equivalent of :func:`combined_statistic_torch`."""
    result = np.logaddexp(
        np.logaddexp(s_h, s_l),
        s_h + s_l,
    )
    return np.asarray(result, dtype=np.float32)


def frame_coherence_numpy(
    frame_h: np.ndarray,
    frame_l: np.ndarray,
    max_shift: int = 1,
    eps: float = 1e-6,
) -> np.ndarray:
    """Measure time-localized agreement between detector frame profiles.

    The profiles are centered independently, cross-correlated over the
    requested shifts, and normalized by the larger detector self-energy.
    The latter prevents a very weak profile from receiving high coherence
    solely because it has the same shape as a stronger profile.
    """
    frame_h = np.asarray(frame_h)
    frame_l = np.asarray(frame_l)

    if frame_h.shape != frame_l.shape:
        raise ValueError("Detector frame profiles must have identical shapes.")
    if frame_h.ndim != 2:
        raise ValueError("Frame profiles must have shape (batch, tokens).")
    if max_shift < 0:
        raise ValueError("max_shift must be non-negative.")

    batch_size, n_tokens = frame_h.shape

    centered_h = frame_h - frame_h.mean(axis=-1, keepdims=True)
    centered_l = frame_l - frame_l.mean(axis=-1, keepdims=True)

    energy_h = np.sum(centered_h * centered_h, axis=-1)
    energy_l = np.sum(centered_l * centered_l, axis=-1)
    denominator = np.maximum(energy_h, energy_l) + eps

    best = np.zeros(batch_size, dtype=np.float32)

    for shift in range(-int(max_shift), int(max_shift) + 1):
        if shift >= 0:
            profile_h = centered_h[:, shift:]
            profile_l = (
                centered_l[:, : n_tokens - shift]
                if shift > 0
                else centered_l
            )
        else:
            profile_h = centered_h[:, : n_tokens + shift]
            profile_l = centered_l[:, -shift:]

        correlation = np.sum(profile_h * profile_l, axis=-1)
        best = np.maximum(best, correlation)

    coherence = best / denominator
    return np.clip(coherence, 0.0, 1.0).astype(
        np.float32,
        copy=False,
    )
