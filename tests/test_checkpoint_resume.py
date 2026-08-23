import pytest
import torch

from castor_gw.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION,
    RESUME_REQUIRED_KEYS,
    build_checkpoint_payload,
    validate_resume_checkpoint,
)


def training_config(use_ema=False):
    return {
        "use_ema": use_ema,
        "seed": 2026,
        "max_epochs": 500,
        "steps_per_epoch": 50,
        "architecture": {
            "num_classes": 2,
            "input_instance_norm": False,
        },
    }


def dataset_manifest():
    return {
        "pregen": {"manifest_sha256": "pregen-hash"},
        "ml4gw": {"manifest_sha256": "ml4gw-hash"},
    }


def rng_state():
    return {
        "python": (3, (), None),
        "numpy": ("MT19937",),
        "torch_cpu": torch.arange(4, dtype=torch.uint8),
    }


def valid_checkpoint(use_ema=False):
    checkpoint = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "inference_weights": "ema" if use_ema else "raw",
        "model_state_dict": {"weight": torch.tensor([1.0])},
        "optimizer_state_dict": {"state": {}, "param_groups": []},
        "scheduler_state_dict": {"last_epoch": 12},
        "rng_state": rng_state(),
        "training_config": training_config(use_ema),
        "dataset_manifest": dataset_manifest(),
        "epoch": 12,
        "global_step": 600,
        "best_metric": 0.25,
    }
    if use_ema:
        checkpoint["ema_model_state_dict"] = {
            "weight": torch.tensor([2.0])
        }
    return checkpoint


def validate(checkpoint, use_ema=False):
    validate_resume_checkpoint(
        checkpoint,
        expected_training_config=training_config(use_ema),
        expected_dataset_manifest=dataset_manifest(),
        use_ema=use_ema,
    )


def test_raw_resume_checkpoint_is_complete():
    checkpoint = valid_checkpoint(use_ema=False)

    validate(checkpoint, use_ema=False)

    assert RESUME_REQUIRED_KEYS <= checkpoint.keys()
    assert "ema_model_state_dict" not in checkpoint


def test_ema_resume_checkpoint_is_complete():
    checkpoint = valid_checkpoint(use_ema=True)

    validate(checkpoint, use_ema=True)

    assert "ema_model_state_dict" in checkpoint


def test_build_raw_checkpoint_payload():
    checkpoint = build_checkpoint_payload(
        model_state_dict={"weight": torch.tensor([1.0])},
        optimizer_state_dict={"state": {}, "param_groups": []},
        scheduler_state_dict={"last_epoch": 12},
        rng_state=rng_state(),
        training_config=training_config(False),
        dataset_manifest=dataset_manifest(),
        epoch=12,
        global_step=600,
        best_metric=0.25,
    )

    assert checkpoint["checkpoint_schema_version"] == 3
    assert checkpoint["inference_weights"] == "raw"
    assert "ema_model_state_dict" not in checkpoint


def test_build_ema_checkpoint_payload():
    checkpoint = build_checkpoint_payload(
        model_state_dict={"weight": torch.tensor([1.0])},
        ema_model_state_dict={"weight": torch.tensor([2.0])},
        optimizer_state_dict={"state": {}, "param_groups": []},
        scheduler_state_dict={"last_epoch": 12},
        rng_state=rng_state(),
        training_config=training_config(True),
        dataset_manifest=dataset_manifest(),
        epoch=12,
        global_step=600,
        best_metric=0.25,
    )

    assert checkpoint["inference_weights"] == "ema"
    assert "ema_model_state_dict" in checkpoint


@pytest.mark.parametrize(
    "missing_key",
    sorted(RESUME_REQUIRED_KEYS),
)
def test_resume_rejects_missing_required_state(missing_key):
    checkpoint = valid_checkpoint()
    del checkpoint[missing_key]

    with pytest.raises(KeyError, match="missing required keys"):
        validate(checkpoint)


@pytest.mark.parametrize(
    "missing_rng_key",
    ["python", "numpy", "torch_cpu"],
)
def test_resume_rejects_incomplete_rng_state(missing_rng_key):
    checkpoint = valid_checkpoint()
    del checkpoint["rng_state"][missing_rng_key]

    with pytest.raises(KeyError, match="RNG state"):
        validate(checkpoint)


def test_resume_rejects_wrong_schema_version():
    checkpoint = valid_checkpoint()
    checkpoint["checkpoint_schema_version"] = 2

    with pytest.raises(ValueError, match="schema version"):
        validate(checkpoint)


def test_resume_rejects_training_configuration_mismatch():
    checkpoint = valid_checkpoint()
    checkpoint["training_config"]["max_epochs"] = 100

    with pytest.raises(ValueError, match="configuration differs"):
        validate(checkpoint)


def test_resume_rejects_dataset_identity_mismatch():
    checkpoint = valid_checkpoint()
    checkpoint["dataset_manifest"]["pregen"][
        "manifest_sha256"
    ] = "different"

    with pytest.raises(ValueError, match="dataset identity differs"):
        validate(checkpoint)


def test_resume_rejects_inference_policy_mismatch():
    checkpoint = valid_checkpoint()
    checkpoint["inference_weights"] = "ema"

    with pytest.raises(ValueError, match="inference-weight"):
        validate(checkpoint)


def test_ema_resume_requires_complete_ema_state():
    checkpoint = valid_checkpoint(use_ema=True)
    del checkpoint["ema_model_state_dict"]

    with pytest.raises(KeyError, match="EMA training"):
        validate(checkpoint, use_ema=True)


def test_builder_rejects_ema_training_without_ema_state():
    with pytest.raises(KeyError, match="EMA training"):
        build_checkpoint_payload(
            model_state_dict={},
            optimizer_state_dict={},
            scheduler_state_dict={},
            rng_state=rng_state(),
            training_config=training_config(True),
            dataset_manifest=dataset_manifest(),
            epoch=0,
            global_step=0,
            best_metric=float("inf"),
        )


def test_builder_rejects_ema_state_for_raw_training():
    with pytest.raises(ValueError, match="Raw-only training"):
        build_checkpoint_payload(
            model_state_dict={},
            ema_model_state_dict={},
            optimizer_state_dict={},
            scheduler_state_dict={},
            rng_state=rng_state(),
            training_config=training_config(False),
            dataset_manifest=dataset_manifest(),
            epoch=0,
            global_step=0,
            best_metric=float("inf"),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("epoch", -1),
        ("epoch", 1.5),
        ("global_step", -1),
        ("global_step", True),
    ],
)
def test_resume_rejects_invalid_progress(field, value):
    checkpoint = valid_checkpoint()
    checkpoint[field] = value

    with pytest.raises(ValueError, match=field):
        validate(checkpoint)


def test_resume_rejects_non_numeric_best_metric():
    checkpoint = valid_checkpoint()
    checkpoint["best_metric"] = "best"

    with pytest.raises(TypeError, match="best_metric"):
        validate(checkpoint)


def test_requested_ema_mode_must_match_expected_configuration():
    checkpoint = valid_checkpoint(use_ema=False)

    with pytest.raises(ValueError, match="Requested EMA mode"):
        validate_resume_checkpoint(
            checkpoint,
            expected_training_config=training_config(False),
            expected_dataset_manifest=dataset_manifest(),
            use_ema=True,
        )
