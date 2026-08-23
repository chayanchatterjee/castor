"""Checkpoint compatibility and inference-weight selection for CASTOR."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from castor_gw.reproducibility import load_torch_checkpoint

WeightPolicy = Literal["auto", "raw", "ema"]
ResolvedWeightPolicy = Literal["raw", "ema"]

_STATE_PREFIXES = ("nn.", "architecture.", "model.")
_VALID_REQUESTED_POLICIES = {"auto", "raw", "ema"}
_VALID_RESOLVED_POLICIES = {"raw", "ema"}


def normalize_state_dict(
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Remove one known legacy wrapper prefix from every state key.

    A collision after normalization is rejected because accepting it would
    make the selected tensor depend on dictionary insertion order.
    """
    normalized: dict[str, Any] = {}

    for original_key, value in state.items():
        key = original_key
        for prefix in _STATE_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break

        if key in normalized:
            raise ValueError(
                "State-dictionary key collision after prefix "
                f"normalization: {original_key!r} maps to {key!r}."
            )

        normalized[key] = value

    return normalized


def raw_model_state(
    checkpoint: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the optimizer-updated model state from a checkpoint."""
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint has no raw model_state_dict")

    return normalize_state_dict(checkpoint["model_state_dict"])


def ema_model_state(
    checkpoint: Mapping[str, Any],
) -> dict[str, Any]:
    """Return a complete exponential-moving-average model state.

    Current checkpoints store a complete ``ema_model_state_dict``. Legacy
    checkpoints stored ordinary model state plus a parameter-only
    ``ema_shadow``; for those files, the shadow parameters intentionally
    replace their raw counterparts while raw buffers are retained.
    """
    if "ema_model_state_dict" in checkpoint:
        return normalize_state_dict(
            checkpoint["ema_model_state_dict"]
        )

    if "ema_shadow" not in checkpoint:
        raise KeyError("Checkpoint has no EMA weights")

    state = normalize_state_dict(
        checkpoint.get("model_state_dict", {})
    )
    shadow = normalize_state_dict(checkpoint["ema_shadow"])
    state.update(shadow)

    return state


def select_model_state(
    checkpoint: Mapping[str, Any],
    policy: str,
) -> dict[str, Any]:
    """Select and normalize one checkpoint model state."""
    if policy == "raw":
        return raw_model_state(checkpoint)
    if policy == "ema":
        return ema_model_state(checkpoint)

    raise ValueError(f"Unknown weight policy: {policy!r}")


def _declared_weight_policy(
    checkpoint: Mapping[str, Any],
) -> ResolvedWeightPolicy:
    """Infer the checkpoint's preferred inference weights."""
    has_ema = (
        "ema_model_state_dict" in checkpoint
        or "ema_shadow" in checkpoint
    )

    declared = checkpoint.get("inference_weights")

    if declared is None:
        use_ema = checkpoint.get("training_config", {}).get(
            "use_ema"
        )

        if use_ema is False:
            declared = "raw"
        elif has_ema:
            declared = "ema"
        else:
            declared = "raw"

    if declared not in _VALID_RESOLVED_POLICIES:
        raise ValueError(
            "Checkpoint declares unknown "
            f"inference_weights={declared!r}."
        )

    return declared


def resolve_weight_policy(
    checkpoint_paths: Sequence[str | os.PathLike[str]],
    requested: str = "auto",
) -> ResolvedWeightPolicy:
    """Resolve one common raw/EMA policy for an inference ensemble."""
    if requested not in _VALID_REQUESTED_POLICIES:
        raise ValueError(f"Unknown weight policy: {requested!r}")

    if not checkpoint_paths:
        raise ValueError("At least one checkpoint path is required.")

    resolved: list[ResolvedWeightPolicy] = []

    for path in checkpoint_paths:
        checkpoint = load_torch_checkpoint(
            path,
            map_location="cpu",
        )

        if not isinstance(checkpoint, Mapping):
            raise TypeError(
                f"Checkpoint {path} does not contain a mapping."
            )

        declared = _declared_weight_policy(checkpoint)
        policy = declared if requested == "auto" else requested

        has_raw = "model_state_dict" in checkpoint
        has_ema = (
            "ema_model_state_dict" in checkpoint
            or "ema_shadow" in checkpoint
        )

        if policy == "raw" and not has_raw:
            raise ValueError(
                f"Checkpoint {path} has no raw model weights."
            )
        if policy == "ema" and not has_ema:
            raise ValueError(
                f"Checkpoint {path} has no EMA weights."
            )

        resolved.append(policy)

    if len(set(resolved)) != 1:
        raise ValueError(
            "Ensemble checkpoints resolve to mixed EMA/raw policies; "
            "choose raw or EMA explicitly, or use a homogeneous ensemble."
        )

    return resolved[0]


__all__ = [
    "ResolvedWeightPolicy",
    "WeightPolicy",
    "ema_model_state",
    "normalize_state_dict",
    "raw_model_state",
    "resolve_weight_policy",
    "select_model_state",
]
