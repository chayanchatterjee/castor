import pytest
import torch
from torch import nn

from castor_gw.checkpoints import (
    ema_model_state,
    normalize_state_dict,
    raw_model_state,
    resolve_weight_policy,
    select_model_state,
)


def save_checkpoint(tmp_path, name, payload):
    path = tmp_path / name
    torch.save(payload, path)
    return path


def test_state_dictionary_prefixes_are_normalized():
    state = {
        "nn.encoder.weight": torch.tensor([1.0]),
        "architecture.head.bias": torch.tensor([2.0]),
        "model.frame.weight": torch.tensor([3.0]),
        "plain": torch.tensor([4.0]),
    }

    normalized = normalize_state_dict(state)

    assert set(normalized) == {
        "encoder.weight",
        "head.bias",
        "frame.weight",
        "plain",
    }


def test_prefix_normalization_rejects_key_collisions():
    state = {
        "head.weight": torch.tensor([1.0]),
        "model.head.weight": torch.tensor([2.0]),
    }

    with pytest.raises(ValueError, match="collision"):
        normalize_state_dict(state)


def test_raw_model_state_requires_raw_weights():
    with pytest.raises(KeyError, match="raw model_state_dict"):
        raw_model_state({})


def test_complete_ema_state_is_preferred():
    checkpoint = {
        "model_state_dict": {
            "head.weight": torch.tensor([1.0]),
        },
        "ema_model_state_dict": {
            "model.head.weight": torch.tensor([2.0]),
        },
        "ema_shadow": {
            "head.weight": torch.tensor([3.0]),
        },
    }

    state = ema_model_state(checkpoint)

    assert set(state) == {"head.weight"}
    torch.testing.assert_close(
        state["head.weight"],
        torch.tensor([2.0]),
    )


def test_legacy_ema_shadow_is_merged_with_raw_state():
    checkpoint = {
        "model_state_dict": {
            "model.buffer": torch.tensor([1.0]),
            "model.head.weight": torch.tensor([2.0]),
        },
        "ema_shadow": {
            "head.weight": torch.tensor([3.0]),
        },
    }

    state = ema_model_state(checkpoint)

    assert set(state) == {"buffer", "head.weight"}
    torch.testing.assert_close(
        state["buffer"],
        torch.tensor([1.0]),
    )
    torch.testing.assert_close(
        state["head.weight"],
        torch.tensor([3.0]),
    )


@pytest.mark.parametrize(
    ("checkpoint", "expected"),
    [
        (
            {
                "inference_weights": "raw",
                "model_state_dict": {},
            },
            "raw",
        ),
        (
            {
                "training_config": {"use_ema": False},
                "model_state_dict": {},
            },
            "raw",
        ),
        (
            {
                "model_state_dict": {},
                "ema_model_state_dict": {},
            },
            "ema",
        ),
        (
            {
                "model_state_dict": {},
            },
            "raw",
        ),
    ],
)
def test_auto_weight_policy_resolution(
    tmp_path,
    checkpoint,
    expected,
):
    path = save_checkpoint(
        tmp_path,
        "checkpoint.pt",
        checkpoint,
    )

    assert resolve_weight_policy([path], "auto") == expected


@pytest.mark.parametrize("requested", ["raw", "ema"])
def test_explicit_weight_policy_overrides_declaration(
    tmp_path,
    requested,
):
    checkpoint = {
        "inference_weights": "raw",
        "model_state_dict": {},
        "ema_model_state_dict": {},
    }
    path = save_checkpoint(
        tmp_path,
        "checkpoint.pt",
        checkpoint,
    )

    assert resolve_weight_policy([path], requested) == requested


def test_mixed_auto_ensemble_is_rejected(tmp_path):
    raw = save_checkpoint(
        tmp_path,
        "raw.pt",
        {
            "inference_weights": "raw",
            "model_state_dict": {},
        },
    )
    ema = save_checkpoint(
        tmp_path,
        "ema.pt",
        {
            "inference_weights": "ema",
            "model_state_dict": {},
            "ema_model_state_dict": {},
        },
    )

    with pytest.raises(ValueError, match="mixed EMA/raw"):
        resolve_weight_policy([raw, ema], "auto")


def test_missing_requested_weights_are_rejected(tmp_path):
    path = save_checkpoint(
        tmp_path,
        "raw.pt",
        {"model_state_dict": {}},
    )

    with pytest.raises(ValueError, match="no EMA weights"):
        resolve_weight_policy([path], "ema")


def test_unknown_requested_policy_is_rejected(tmp_path):
    path = save_checkpoint(
        tmp_path,
        "checkpoint.pt",
        {"model_state_dict": {}},
    )

    with pytest.raises(ValueError, match="Unknown weight policy"):
        resolve_weight_policy([path], "invalid")


def test_unknown_declared_policy_is_rejected(tmp_path):
    path = save_checkpoint(
        tmp_path,
        "checkpoint.pt",
        {
            "inference_weights": "averaged",
            "model_state_dict": {},
        },
    )

    with pytest.raises(ValueError, match="unknown inference_weights"):
        resolve_weight_policy([path], "auto")


def test_select_model_state_rejects_unknown_policy():
    with pytest.raises(ValueError, match="Unknown weight policy"):
        select_model_state({}, "invalid")


def test_unknown_state_keys_are_not_silently_filtered():
    model = nn.Linear(2, 1)
    checkpoint = {
        "model_state_dict": {
            **model.state_dict(),
            "obsolete_branch.weight": torch.tensor([1.0]),
        }
    }

    state = raw_model_state(checkpoint)

    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_state_dict(state, strict=True)
