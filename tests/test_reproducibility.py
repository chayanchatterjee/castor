import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from castor_gw.reproducibility import (
    atomic_torch_save,
    canonical_json,
    capture_rng_state,
    compare_provenance,
    directory_manifest,
    file_identity,
    load_torch_checkpoint,
    restore_rng_state,
    seed_everything,
    sha256_file,
)


def test_canonical_json_is_order_independent():
    first = {"b": 2, "a": {"y": 4, "x": 3}}
    second = {"a": {"x": 3, "y": 4}, "b": 2}

    assert canonical_json(first) == canonical_json(second)
    assert canonical_json(first) == '{"a":{"x":3,"y":4},"b":2}'


def test_file_hash_and_identity(tmp_path):
    path = tmp_path / "input.hdf"
    content = b"CASTOR\n"
    path.write_bytes(content)

    expected_hash = hashlib.sha256(content).hexdigest()

    assert sha256_file(path) == expected_hash

    identity = file_identity(path)

    assert identity["path"] == str(path.resolve())
    assert identity["size_bytes"] == len(content)
    assert identity["mtime_ns"] == path.stat().st_mtime_ns
    assert identity["sha256"] == expected_hash


def test_file_identity_can_skip_content_hash(tmp_path):
    path = tmp_path / "input.hdf"
    path.write_bytes(b"data")

    identity = file_identity(path, content_hash=False)

    assert "sha256" not in identity


def test_directory_manifest_is_filtered_and_stable(tmp_path):
    (tmp_path / "b.hdf").write_bytes(b"b")
    (tmp_path / "a.h5").write_bytes(b"a")
    (tmp_path / "ignored.txt").write_text("ignored")

    first = directory_manifest(tmp_path)
    second = directory_manifest(tmp_path)

    filenames = [
        Path(entry["path"]).name
        for entry in first["files"]
    ]

    assert filenames == ["a.h5", "b.hdf"]
    assert first == second
    assert len(first["manifest_sha256"]) == 64
    assert all("sha256" not in entry for entry in first["files"])


def test_seed_everything_reproduces_all_cpu_sequences():
    seed_everything(2026)

    expected_python = [random.random() for _ in range(4)]
    expected_numpy = np.random.random(4)
    expected_torch = torch.rand(4)

    seed_everything(2026)

    actual_python = [random.random() for _ in range(4)]
    actual_numpy = np.random.random(4)
    actual_torch = torch.rand(4)

    assert actual_python == expected_python
    np.testing.assert_array_equal(actual_numpy, expected_numpy)
    torch.testing.assert_close(actual_torch, expected_torch)


def test_rng_state_can_be_captured_and_restored():
    seed_everything(17)
    state = capture_rng_state()

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(3)

    random.random()
    np.random.random()
    torch.rand(3)

    restore_rng_state(state)

    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    torch.testing.assert_close(torch.rand(3), expected_torch)


def test_deterministic_algorithms_can_be_enabled_and_disabled():
    seed_everything(1, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()

    seed_everything(1, deterministic=False)
    assert not torch.are_deterministic_algorithms_enabled()


def test_atomic_checkpoint_round_trip(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"
    payload = {
        "epoch": 12,
        "tensor": torch.tensor([1.0, 2.0, 3.0]),
    }

    atomic_torch_save(payload, checkpoint)
    restored = load_torch_checkpoint(
        checkpoint,
        map_location="cpu",
    )

    assert restored["epoch"] == payload["epoch"]
    torch.testing.assert_close(
        restored["tensor"],
        payload["tensor"],
    )

    temporary_files = list(tmp_path.glob(".checkpoint.pt.*.tmp"))
    assert temporary_files == []


def test_atomic_checkpoint_can_replace_existing_file(tmp_path):
    checkpoint = tmp_path / "checkpoint.pt"

    atomic_torch_save({"epoch": 1}, checkpoint)
    atomic_torch_save({"epoch": 2}, checkpoint)

    restored = load_torch_checkpoint(
        checkpoint,
        map_location="cpu",
    )

    assert restored["epoch"] == 2


def test_compare_provenance_reports_sorted_top_level_differences():
    expected = {
        "seed": 2026,
        "weights": "raw",
        "preprocessing": {"scale": 32.0},
    }
    actual = {
        "seed": 7,
        "weights": "raw",
        "preprocessing": {"scale": 1.0},
        "extra": True,
    }

    differences = compare_provenance(expected, actual)

    assert len(differences) == 3
    assert differences[0].startswith("extra:")
    assert differences[1].startswith("preprocessing:")
    assert differences[2].startswith("seed:")
    assert compare_provenance(expected, expected) == []
