"""Checkpoint compatibility and inference-weight selection for CASTOR."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from numbers import Integral, Real
from typing import Any, Literal

from castor_gw.reproducibility import (
    canonical_json,
    load_torch_checkpoint,
)

CHECKPOINT_SCHEMA_VERSION = 3

RESUME_REQUIRED_KEYS = frozenset(
    {
        "best_metric",
        "checkpoint_schema_version",
        "dataset_manifest",
        "epoch",
        "global_step",
        "inference_weights",
        "model_state_dict",
        "optimizer_state_dict",
        "rng_state",
        "scheduler_state_dict",
        "training_config",
    }
)

_REQUIRED_RNG_KEYS = frozenset(
    {"python", "numpy", "torch_cpu"}
)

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


def validate_resume_checkpoint(
    checkpoint: Mapping[str, Any],
    *,
    expected_training_config: Mapping[str, Any],
    expected_dataset_manifest: Mapping[str, Any],
    use_ema: bool,
) -> None:
    """Validate every state required for an exact training resume."""
    missing = sorted(RESUME_REQUIRED_KEYS - set(checkpoint))
    if missing:
        raise KeyError(
            "Exact resume checkpoint is missing required keys: "
            + ", ".join(missing)
        )

    schema_version = checkpoint["checkpoint_schema_version"]
    if schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported checkpoint schema version: "
            f"expected {CHECKPOINT_SCHEMA_VERSION}, "
            f"received {schema_version!r}."
        )

    saved_config = checkpoint["training_config"]
    saved_manifest = checkpoint["dataset_manifest"]
    rng_state = checkpoint["rng_state"]

    for name, value in (
        ("training_config", saved_config),
        ("dataset_manifest", saved_manifest),
        ("rng_state", rng_state),
        ("model_state_dict", checkpoint["model_state_dict"]),
        ("optimizer_state_dict", checkpoint["optimizer_state_dict"]),
        ("scheduler_state_dict", checkpoint["scheduler_state_dict"]),
    ):
        if not isinstance(value, Mapping):
            raise TypeError(f"Checkpoint {name} must be a mapping.")

    missing_rng = sorted(_REQUIRED_RNG_KEYS - set(rng_state))
    if missing_rng:
        raise KeyError(
            "Exact resume RNG state is missing required keys: "
            + ", ".join(missing_rng)
        )

    expected_use_ema = expected_training_config.get("use_ema")
    saved_use_ema = saved_config.get("use_ema")
    if not isinstance(expected_use_ema, bool):
        raise TypeError(
            "Expected training configuration must declare boolean use_ema."
        )
    if not isinstance(saved_use_ema, bool):
        raise TypeError(
            "Checkpoint training configuration must declare boolean use_ema."
        )
    if expected_use_ema != use_ema:
        raise ValueError(
            "Requested EMA mode differs from the expected training "
            "configuration."
        )

    if canonical_json(saved_config) != canonical_json(
        expected_training_config
    ):
        raise ValueError(
            "Checkpoint training configuration differs from this run."
        )

    if canonical_json(saved_manifest) != canonical_json(
        expected_dataset_manifest
    ):
        raise ValueError(
            "Checkpoint input dataset identity differs from this run."
        )

    expected_policy = "ema" if use_ema else "raw"
    if checkpoint["inference_weights"] != expected_policy:
        raise ValueError(
            "Checkpoint inference-weight declaration is inconsistent "
            f"with training: expected {expected_policy!r}, received "
            f"{checkpoint['inference_weights']!r}."
        )

    if use_ema and "ema_model_state_dict" not in checkpoint:
        raise KeyError(
            "EMA training requires a complete ema_model_state_dict."
        )
    if use_ema and not isinstance(
        checkpoint["ema_model_state_dict"], Mapping
    ):
        raise TypeError(
            "Checkpoint ema_model_state_dict must be a mapping."
        )

    for name in ("epoch", "global_step"):
        value = checkpoint[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 0
        ):
            raise ValueError(
                f"Checkpoint {name} must be a non-negative integer."
            )

    best_metric = checkpoint["best_metric"]
    if isinstance(best_metric, bool) or not isinstance(best_metric, Real):
        raise TypeError(
            "Checkpoint best_metric must be a real number."
        )


def build_checkpoint_payload(
    *,
    model_state_dict: Mapping[str, Any],
    optimizer_state_dict: Mapping[str, Any],
    scheduler_state_dict: Mapping[str, Any],
    rng_state: Mapping[str, Any],
    training_config: Mapping[str, Any],
    dataset_manifest: Mapping[str, Any],
    epoch: int,
    global_step: int,
    best_metric: Real,
    ema_model_state_dict: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and validate a schema-3 resumable checkpoint payload."""
    config = dict(training_config)
    manifest = dict(dataset_manifest)
    use_ema = config.get("use_ema")

    if not isinstance(use_ema, bool):
        raise TypeError(
            "Training configuration must declare boolean use_ema."
        )
    if use_ema and ema_model_state_dict is None:
        raise KeyError(
            "EMA training requires a complete ema_model_state_dict."
        )
    if not use_ema and ema_model_state_dict is not None:
        raise ValueError(
            "Raw-only training must not supply EMA model weights."
        )

    payload: dict[str, Any] = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "inference_weights": "ema" if use_ema else "raw",
        "model_state_dict": dict(model_state_dict),
        "optimizer_state_dict": dict(optimizer_state_dict),
        "scheduler_state_dict": dict(scheduler_state_dict),
        "rng_state": dict(rng_state),
        "training_config": config,
        "dataset_manifest": manifest,
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
    }

    if ema_model_state_dict is not None:
        payload["ema_model_state_dict"] = dict(
            ema_model_state_dict
        )

    validate_resume_checkpoint(
        payload,
        expected_training_config=config,
        expected_dataset_manifest=manifest,
        use_ema=use_ema,
    )

    return payload


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "RESUME_REQUIRED_KEYS",
    "ResolvedWeightPolicy",
    "WeightPolicy",
    "build_checkpoint_payload",
    "ema_model_state",
    "normalize_state_dict",
    "raw_model_state",
    "resolve_weight_policy",
    "select_model_state",
    "validate_resume_checkpoint",
]
