"""Reproducibility, provenance, and checkpoint helpers for CASTOR."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROVENANCE_SCHEMA_VERSION = 1


def canonical_json(value: Any) -> str:
    """Return a stable JSON representation for hashing and metadata."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def sha256_file(
    path: str | os.PathLike[str],
    chunk_size: int = 8 << 20,
) -> str:
    """Calculate a file's SHA-256 digest without loading it at once."""
    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def file_identity(
    path: str | os.PathLike[str],
    *,
    content_hash: bool = True,
) -> dict[str, Any]:
    """Describe a file strongly enough for cache-reuse decisions."""
    resolved = Path(path).expanduser().resolve(strict=True)
    stat = resolved.stat()

    identity: dict[str, Any] = {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }

    if content_hash:
        identity["sha256"] = sha256_file(resolved)

    return identity


def directory_manifest(
    path: str | os.PathLike[str],
    *,
    suffixes: tuple[str, ...] = (".h5", ".hdf", ".hdf5"),
    content_hash: bool = False,
) -> dict[str, Any]:
    """Create a stable identity for matching files in one directory."""
    root = Path(path).expanduser().resolve(strict=True)

    files = [
        candidate
        for candidate in sorted(root.iterdir())
        if candidate.is_file()
        and candidate.suffix.lower() in suffixes
    ]

    entries = [
        file_identity(candidate, content_hash=content_hash)
        for candidate in files
    ]

    manifest: dict[str, Any] = {
        "path": str(root),
        "files": entries,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        canonical_json(manifest).encode()
    ).hexdigest()

    return manifest


def seed_everything(
    seed: int,
    *,
    deterministic: bool = True,
) -> None:
    """Seed Python, NumPy, and PyTorch and configure determinism.

    Setting ``PYTHONHASHSEED`` affects child processes launched after this
    call. Python's current-process hash seed is chosen during interpreter
    startup and cannot be changed at runtime.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        os.environ.setdefault(
            "CUBLAS_WORKSPACE_CONFIG",
            ":4096:8",
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(
        deterministic,
        warn_only=deterministic,
    )


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python from a PyTorch DataLoader worker seed."""
    del worker_id

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def capture_rng_state() -> dict[str, Any]:
    """Capture all random-number-generator states used by CASTOR."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore random-number-generator states saved by CASTOR."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])

    cpu_state = (
        state["torch_cpu"]
        .detach()
        .cpu()
        .to(dtype=torch.uint8)
    )
    torch.set_rng_state(cpu_state)

    if torch.cuda.is_available() and "torch_cuda" in state:
        cuda_states = [
            value.detach().cpu().to(dtype=torch.uint8)
            for value in state["torch_cuda"]
        ]
        torch.cuda.set_rng_state_all(cuda_states)


def atomic_torch_save(
    payload: Any,
    path: str | os.PathLike[str],
) -> None:
    """Atomically replace a checkpoint after a successful save."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(file_descriptor)

    try:
        torch.save(payload, temporary_name)
        os.replace(temporary_name, destination)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_torch_checkpoint(
    path: str | os.PathLike[str],
    *,
    map_location: Any,
) -> Any:
    """Load a trusted CASTOR checkpoint across PyTorch releases.

    PyTorch checkpoints may contain pickled Python objects. Only load
    checkpoints obtained from trusted sources.
    """
    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )


def compare_provenance(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
) -> list[str]:
    """Return sorted top-level differences between provenance mappings."""
    differences = []

    for key in sorted(set(expected) | set(actual)):
        if expected.get(key) != actual.get(key):
            differences.append(
                f"{key}: expected={expected.get(key)!r}, "
                f"cached={actual.get(key)!r}"
            )

    return differences
