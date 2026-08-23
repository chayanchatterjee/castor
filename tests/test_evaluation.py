import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import castor_gw.cli.evaluate as evaluate_cli
from castor_gw.cli.evaluate import main
from castor_gw.evaluation import (
    build_provenance,
    evaluator_identity,
    provenance_differences,
    validate_evaluation_input,
)
from castor_gw.models import TDSiameseModel
from castor_gw.preprocessing import prewhiten_file


def _write_strain(path: Path, *, mismatched_start: bool = False) -> None:
    with h5py.File(path, "w") as stream:
        for detector in ("H1", "L1"):
            group = stream.create_group(detector)
            dataset = group.create_dataset(
                "segment-0", data=np.linspace(-1, 1, 64, dtype=np.float32)
            )
            dataset.attrs["delta_t"] = 1 / 32
            dataset.attrs["start_time"] = (
                1_234_567_890.25
                if detector == "H1" or not mismatched_start
                else 1_234_567_891.25
            )


def _write_checkpoint(path: Path) -> None:
    model = TDSiameseModel(
        sample_rate=32,
        kernel_length=1.0,
        d_model=12,
        n_layers=1,
        n_heads=3,
        input_instance_norm=False,
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "inference_weights": "raw",
            "training_config": {
                "sample_rate": 32.0,
                "kernel_length": 1.0,
                "pregen_scale": 1.0,
                "use_ema": False,
                "architecture": {
                    "n_detectors": 2,
                    "d_model": 12,
                    "n_layers": 1,
                    "n_heads": 3,
                    "num_classes": 2,
                    "input_instance_norm": False,
                },
            },
        },
        path,
    )


def test_input_validation_rejects_detector_timing_mismatch(tmp_path):
    input_path = tmp_path / "mismatch.h5"
    _write_strain(input_path, mismatched_start=True)

    with pytest.raises(ValueError, match="start_time"):
        validate_evaluation_input(
            input_path,
            model_sample_rate=32,
            slice_duration=1.0,
            kernel_length=1.0,
            step_size=0.5,
        )


def test_input_validation_rejects_window_model_mismatch(tmp_path):
    input_path = tmp_path / "strain.h5"
    _write_strain(input_path)

    with pytest.raises(ValueError, match="slice_duration"):
        validate_evaluation_input(
            input_path,
            model_sample_rate=32,
            slice_duration=2.0,
            kernel_length=1.0,
            step_size=0.5,
        )


def test_input_validation_rejects_nonfinite_start_time(tmp_path):
    input_path = tmp_path / "nonfinite.h5"
    _write_strain(input_path)
    with h5py.File(input_path, "a") as stream:
        stream["H1"]["segment-0"].attrs["start_time"] = np.inf
        stream["L1"]["segment-0"].attrs["start_time"] = np.inf

    with pytest.raises(ValueError, match="invalid start_time"):
        validate_evaluation_input(
            input_path,
            model_sample_rate=32,
            slice_duration=1.0,
            kernel_length=1.0,
            step_size=0.5,
        )


def test_cli_rejects_input_output_path_collision(tmp_path):
    shared = tmp_path / "shared.h5"
    checkpoint = tmp_path / "model.pt"

    with pytest.raises(ValueError, match="paths must be distinct"):
        main(
            [
                "--inputfile",
                str(shared),
                "--outputfile",
                str(shared),
                "--checkpoint",
                str(checkpoint),
                "--white",
            ]
        )


def test_prewhitening_rejects_source_destination_collision(tmp_path):
    shared = tmp_path / "shared.h5"

    with pytest.raises(ValueError, match="input and output paths must be distinct"):
        prewhiten_file(
            shared,
            shared,
            detectors=("H1", "L1"),
            low_frequency_cutoff=15.0,
            segment_duration=4.0,
            max_filter_duration=4.0,
            bandpass_lower=20.0,
            bandpass_upper=None,
            force=True,
            input_content_hash=True,
        )


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--scale", "nan", "scale must be finite"),
        ("--batch-size", "0", "batch_size must be positive"),
        ("--eval-workers", "-1", "eval_workers must be non-negative"),
    ],
)
def test_cli_rejects_invalid_numeric_arguments(
    tmp_path, option, value, message
):
    with pytest.raises(ValueError, match=message):
        main(
            [
                "--inputfile",
                str(tmp_path / "input.h5"),
                "--outputfile",
                str(tmp_path / "output.h5"),
                "--checkpoint",
                str(tmp_path / "model.pt"),
                "--white",
                option,
                value,
            ]
        )


def test_colored_input_is_validated_before_whitening(tmp_path, monkeypatch):
    input_path = tmp_path / "mismatch.h5"
    checkpoint = tmp_path / "model.pt"
    _write_strain(input_path, mismatched_start=True)
    _write_checkpoint(checkpoint)
    called = False

    def unexpected_whitening(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(evaluate_cli, "prewhiten_file", unexpected_whitening)

    with pytest.raises(ValueError, match="start_time"):
        main(
            [
                "--inputfile",
                str(input_path),
                "--outputfile",
                str(tmp_path / "output.h5"),
                "--checkpoint",
                str(checkpoint),
                "--debug-whitened-file",
                str(tmp_path / "white.h5"),
                "--weights",
                "raw",
                "--model-sample-rate",
                "32",
                "--scale",
                "1",
            ]
        )

    assert called is False


def test_provenance_contains_packaged_evaluator_identity(tmp_path):
    input_path = tmp_path / "input.h5"
    checkpoint = tmp_path / "model.pt"
    input_path.write_bytes(b"input")
    checkpoint.write_bytes(b"checkpoint")

    provenance = build_provenance(
        checkpoints=[checkpoint],
        input_file=input_path,
        evaluation_file=input_path,
        input_content_hash=True,
        model={"name": "tiny"},
        preprocessing={"scale": 32.0},
        ranking={"name": "test"},
        seed=2026,
        deterministic=True,
    )

    assert provenance["evaluator"] == evaluator_identity()
    assert "evaluation.py" in provenance["evaluator"]["source_sha256"]
    assert "models/castor.py" in provenance["evaluator"]["source_sha256"]


def test_castor_evaluation_end_to_end_and_cache_reuse(tmp_path):
    input_path = tmp_path / "white.h5"
    checkpoint = tmp_path / "model.pt"
    output = tmp_path / "output.h5"
    cache = tmp_path / "cache.h5"
    _write_strain(input_path)
    _write_checkpoint(checkpoint)

    arguments = [
        "--inputfile",
        str(input_path),
        "--outputfile",
        str(output),
        "--checkpoint",
        str(checkpoint),
        "--cache-file",
        str(cache),
        "--white",
        "--weights",
        "raw",
        "--no-input-instance-norm",
        "--model-sample-rate",
        "32",
        "--d-model",
        "12",
        "--n-layers",
        "1",
        "--n-heads",
        "3",
        "--step-size",
        "0.5",
        "--scale",
        "1",
        "--score-threshold",
        "-100",
        "--frame-max-shift",
        "0",
        "--batch-size",
        "2",
        "--eval-workers",
        "0",
        "--num-timeslides",
        "1",
        "--timeslide-step",
        "0.5",
        "--device",
        "cpu",
    ]
    assert main([*arguments, "--force"]) == 0

    with h5py.File(output, "r") as stream:
        assert stream["time"].dtype == np.dtype("float64")
        assert stream["stat"].dtype == np.dtype("float32")
        provenance = json.loads(stream.attrs["provenance_json"])
        assert provenance["model"]["weights"] == "raw"
        assert provenance["evaluator"]["package"] == "castor-gw"
        assert provenance["ranking"]["num_timeslides"] == 1
        assert provenance["ranking"]["timeslide_step"] == 0.5
        assert stream["bg_time"].dtype == np.dtype("float64")
        assert stream["bg_stat"].dtype == np.dtype("float32")

    with h5py.File(cache, "r") as stream:
        assert stream["segment-0"]["times"].dtype == np.dtype("float64")
        assert stream["segment-0"]["p_class_H"].shape[1] == 2

    with h5py.File(output, "a") as stream:
        del stream["stat"]

    assert main(arguments) == 0
    with h5py.File(output, "r") as stream:
        assert "stat" in stream
        assert "bg_time" in stream


def test_cache_rejects_changed_scientific_provenance(tmp_path):
    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as stream:
        stream.attrs["provenance_json"] = json.dumps(
            {"model": {"d_model": 12}, "evaluator": {"version": "old"}}
        )

    differences = provenance_differences(
        cache,
        {"model": {"d_model": 24}, "evaluator": {"version": "new"}},
    )
    assert len(differences) == 2
    assert differences[0].startswith("evaluator:")
    assert differences[1].startswith("model:")
