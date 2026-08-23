"""Continuous-data inference, caching, and trigger generation for CASTOR."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn

from castor_gw import __version__
from castor_gw.checkpoints import select_model_state
from castor_gw.models import (
    TDSiameseModel,
    combined_statistic_numpy,
    frame_coherence_numpy,
    signal_log_odds_from_logits_torch,
)
from castor_gw.reproducibility import (
    PROVENANCE_SCHEMA_VERSION,
    canonical_json,
    compare_provenance,
    file_identity,
    load_torch_checkpoint,
)

DEFAULT_SCALE = 32.0
DETECTORS = ("H1", "L1")
CACHE_DATASETS = frozenset(
    {"times", "score", "s_sig_H", "s_sig_L", "frame_H", "frame_L"}
)
ZERO_LAG_OUTPUT_DATASETS = frozenset({"time", "stat", "var", "all_vals"})
BACKGROUND_OUTPUT_DATASETS = frozenset({"bg_time", "bg_stat", "bg_all_vals"})
LOGGER = logging.getLogger(__name__)


def _source_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluator_identity() -> dict[str, Any]:
    """Identify all packaged source files that affect inference results."""
    package = Path(__file__).resolve().parent
    relative_files = (
        "evaluation.py",
        "preprocessing.py",
        "models/castor.py",
        "models/statistics.py",
        "checkpoints.py",
        "reproducibility.py",
        "cli/evaluate.py",
    )
    return {
        "package": "castor-gw",
        "version": __version__,
        "source_sha256": {
            name: _source_digest(package / name) for name in relative_files
        },
    }


def validate_evaluation_input(
    path: str | os.PathLike[str],
    *,
    detectors: Sequence[str] = DETECTORS,
    model_sample_rate: int,
    slice_duration: float,
    kernel_length: float,
    step_size: float,
) -> tuple[list[str], int, int]:
    """Validate detector alignment and return keys, rate, and slice length."""
    if tuple(detectors) != DETECTORS:
        raise ValueError("CASTOR evaluation requires the H1 and L1 detectors.")
    if slice_duration != kernel_length:
        raise ValueError("slice_duration must equal the model kernel_length.")
    if step_size <= 0:
        raise ValueError("step_size must be positive.")
    if model_sample_rate <= 0:
        raise ValueError("model_sample_rate must be positive.")

    common_delta_t: float | None = None
    with h5py.File(path, "r") as stream:
        for detector in detectors:
            if detector not in stream or not isinstance(stream[detector], h5py.Group):
                raise ValueError(f"input is missing detector group {detector!r}.")

        detector_keys = [set(stream[detector].keys()) for detector in detectors]
        if not detector_keys[0]:
            raise ValueError("input contains no strain segments.")
        if detector_keys[0] != detector_keys[1]:
            missing_h = sorted(detector_keys[1] - detector_keys[0])
            missing_l = sorted(detector_keys[0] - detector_keys[1])
            raise ValueError(
                "detector segment keys differ: "
                f"missing from H1={missing_h}, missing from L1={missing_l}."
            )

        keys = sorted(detector_keys[0])
        for key in keys:
            reference = stream[detectors[0]][key]
            if reference.ndim != 1:
                raise ValueError(f"segment {key!r} must contain one-dimensional strain.")
            for attribute in ("delta_t", "start_time"):
                if attribute not in reference.attrs:
                    raise ValueError(f"segment {key!r} is missing {attribute!r}.")

            delta_t = float(reference.attrs["delta_t"])
            start_time = float(reference.attrs["start_time"])
            if not np.isfinite(delta_t) or delta_t <= 0:
                raise ValueError(f"segment {key!r} has invalid delta_t={delta_t!r}.")
            if not np.isfinite(start_time):
                raise ValueError(
                    f"segment {key!r} has invalid start_time={start_time!r}."
                )
            if common_delta_t is None:
                common_delta_t = delta_t
            elif not np.isclose(delta_t, common_delta_t, rtol=0, atol=1e-15):
                raise ValueError("all segments must have the same sample rate.")

            for detector in detectors[1:]:
                candidate = stream[detector][key]
                if candidate.ndim != 1 or candidate.shape != reference.shape:
                    raise ValueError(
                        f"detector arrays for segment {key!r} have different shapes."
                    )
                for attribute, expected in (
                    ("delta_t", delta_t),
                    ("start_time", start_time),
                ):
                    if attribute not in candidate.attrs or not np.isclose(
                        float(candidate.attrs.get(attribute, np.nan)),
                        expected,
                        rtol=0,
                        atol=1e-12,
                    ):
                        raise ValueError(
                            f"detectors disagree on {attribute} for segment {key!r}."
                        )

    assert common_delta_t is not None
    input_sample_rate = round(1.0 / common_delta_t)
    if not np.isclose(
        input_sample_rate * common_delta_t, 1.0, rtol=0, atol=1e-9
    ):
        raise ValueError("input delta_t does not represent an integral sample rate.")
    if input_sample_rate % model_sample_rate:
        raise ValueError(
            f"input sample rate {input_sample_rate} is not divisible by "
            f"model sample rate {model_sample_rate}."
        )

    slice_length = round(slice_duration * input_sample_rate)
    with h5py.File(path, "r") as stream:
        for key in keys:
            if len(stream[detectors[0]][key]) < slice_length:
                raise ValueError(f"segment {key!r} is shorter than one model window.")
    return keys, input_sample_rate, slice_length


class SegmentSlicer(torch.utils.data.IterableDataset):
    """Stream fixed-duration, overlapping strain windows from one HDF5 segment."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        key: str,
        *,
        detectors: Sequence[str] = DETECTORS,
        step_size: float,
        slice_length: int,
    ) -> None:
        super().__init__()
        self.path = str(path)
        self.key = key
        self.detectors = tuple(detectors)
        self.slice_length = int(slice_length)
        with h5py.File(path, "r") as stream:
            dataset = stream[self.detectors[0]][key]
            self.delta_t = float(dataset.attrs["delta_t"])
            self.start_time = float(dataset.attrs["start_time"])
            self.n_samples = len(dataset)
        self.index_step = round(step_size / self.delta_t)
        if self.index_step < 1:
            raise ValueError("step_size is smaller than one input sample.")
        self.num_slices = 1 + (self.n_samples - self.slice_length) // self.index_step

    def __len__(self) -> int:
        return self.num_slices

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker_id = 0 if info is None else info.id
        workers = 1 if info is None else info.num_workers
        per_worker, remainder = divmod(self.num_slices, workers)
        first = worker_id * per_worker + min(worker_id, remainder)
        last = (worker_id + 1) * per_worker + min(worker_id + 1, remainder)

        with h5py.File(self.path, "r") as stream:
            datasets = [stream[name][self.key] for name in self.detectors]
            for slice_index in range(first, last):
                sample = slice_index * self.index_step
                strain = np.stack(
                    [dataset[sample : sample + self.slice_length] for dataset in datasets]
                ).astype(np.float32, copy=False)
                time = self.start_time + sample * self.delta_t
                yield torch.from_numpy(strain), torch.tensor(time, dtype=torch.float64)


class EnsembleInference(nn.Module):
    """Average per-detector quantities across independently trained models."""

    def __init__(self, models: Sequence[TDSiameseModel]) -> None:
        super().__init__()
        if not models:
            raise ValueError("at least one model is required.")
        self.models = nn.ModuleList(models)

    @torch.no_grad()
    def forward(self, strain: torch.Tensor) -> dict[str, torch.Tensor]:
        log_odds = []
        probabilities = []
        frames = []
        for model in self.models:
            output = model(strain)
            logits = output["class_logits"]
            log_odds.append(signal_log_odds_from_logits_torch(logits))
            probabilities.append(torch.softmax(logits, dim=-1))
            frames.append(torch.sigmoid(output["frame_logits"]))
        return {
            "s_sig": torch.stack(log_odds).mean(0),
            "p_class": torch.stack(probabilities).mean(0),
            "frame": torch.stack(frames).mean(0),
        }


def validate_checkpoint_configuration(
    paths: Sequence[str | os.PathLike[str]],
    *,
    architecture: Mapping[str, Any],
    training: Mapping[str, Any],
) -> None:
    """Reject recorded checkpoint settings that conflict with evaluation."""
    for path in paths:
        checkpoint = load_torch_checkpoint(path, map_location="cpu")
        config = checkpoint.get("training_config", {})
        for name, expected in training.items():
            if name in config and config[name] != expected:
                raise ValueError(
                    f"checkpoint {path} records {name}={config[name]!r}; "
                    f"evaluation requested {expected!r}."
                )
        recorded = config.get("architecture")
        if recorded is None:
            LOGGER.warning("Legacy checkpoint %s has no architecture metadata", path)
            continue
        for name, expected in architecture.items():
            if name in recorded and recorded[name] != expected:
                raise ValueError(
                    f"checkpoint {path} records {name}={recorded[name]!r}; "
                    f"evaluation requested {expected!r}."
                )


def load_ensemble(
    paths: Sequence[str | os.PathLike[str]],
    *,
    device: str | torch.device,
    weight_policy: str,
    model_kwargs: Mapping[str, Any],
) -> EnsembleInference:
    """Load one inference ensemble using the canonical packaged architecture."""
    models = []
    for path in paths:
        checkpoint = load_torch_checkpoint(path, map_location=device)
        model = TDSiameseModel(**model_kwargs).to(device)
        model.load_state_dict(select_model_state(checkpoint, weight_policy), strict=True)
        models.append(model.eval())
    return EnsembleInference(models).to(device).eval()


def cluster_trigger_list(
    triggers: Sequence[Sequence[float]], threshold: float
) -> list[list[float]]:
    """Transitively cluster triggers and keep the loudest in each cluster."""
    if threshold < 0:
        raise ValueError("cluster threshold must be non-negative.")
    if not triggers:
        return []
    ordered = sorted(triggers, key=lambda item: item[0])
    clusters = [[ordered[0]]]
    for trigger in ordered[1:]:
        if trigger[0] - clusters[-1][-1][0] > threshold:
            clusters.append([trigger])
        else:
            clusters[-1].append(trigger)
    return [
        [float(item[0]), float(item[1])]
        for cluster in clusters
        for item in [max(cluster, key=lambda candidate: candidate[1])]
    ]


def cluster_triggers(
    triggers: Mapping[str, Sequence[Sequence[float]]],
    *,
    threshold: float,
    variance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster every segment independently and return evaluator arrays."""
    events = []
    for segment in triggers.values():
        events.extend(cluster_trigger_list(segment, threshold))
    return (
        np.asarray([event[0] for event in events], dtype=np.float64),
        np.asarray([event[1] for event in events], dtype=np.float32),
        np.full(len(events), variance, dtype=np.float32),
    )


def run_inference_and_cache(
    slicers: Sequence[SegmentSlicer],
    inference: EnsembleInference,
    cache_path: str | os.PathLike[str],
    *,
    device: str | torch.device,
    threshold: float,
    workers: int,
    batch_size: int,
    model_sample_rate: int,
    input_sample_rate: int,
    kernel_length: float,
    scale: float,
    frame_weight: float,
    frame_max_shift: int,
    provenance: Mapping[str, Any],
) -> tuple[dict[str, list[list[float]]], list[np.ndarray]]:
    """Run zero-lag inference and save all reusable detector-local terms."""
    if scale == 0:
        raise ValueError("scale must be non-zero.")
    if frame_max_shift < 0:
        raise ValueError("frame_max_shift must be non-negative.")
    decimation = input_sample_rate // model_sample_rate
    event_offset = kernel_length / 2
    triggers: dict[str, list[list[float]]] = {}
    all_scores: list[np.ndarray] = []

    with h5py.File(cache_path, "w") as cache:
        cache.attrs["provenance_json"] = canonical_json(provenance)
        cache.attrs["score_name"] = "usr_plus_mean_centered_frame_coherence"
        cache.attrs["frame_weight"] = frame_weight
        cache.attrs["frame_max_shift"] = frame_max_shift
        cache.attrs["event_offset"] = event_offset

        for slicer in slicers:
            loader = torch.utils.data.DataLoader(
                slicer,
                batch_size=batch_size,
                num_workers=workers,
                pin_memory=str(device).startswith("cuda"),
                persistent_workers=False,
            )
            collected: dict[str, list[np.ndarray]] = {
                name: []
                for name in CACHE_DATASETS | {"p_class_H", "p_class_L"}
            }
            segment_triggers = []
            for strain, times in loader:
                strain = strain.to(device, non_blocking=True)
                if decimation != 1:
                    strain = strain[:, :, ::decimation]
                strain = strain / float(scale)
                output = inference(strain)
                signal = output["s_sig"].cpu().numpy().astype(np.float32)
                probabilities = output["p_class"].cpu().numpy().astype(np.float32)
                frames = output["frame"].cpu().numpy().astype(np.float32)
                usr = combined_statistic_numpy(signal[:, 0], signal[:, 1])
                coherence = frame_coherence_numpy(
                    frames[:, 0], frames[:, 1], max_shift=frame_max_shift
                )
                score = np.asarray(usr + frame_weight * coherence, dtype=np.float32)
                time_values = times.numpy().astype(np.float64)
                all_scores.append(score)
                values = {
                    "times": time_values,
                    "score": score,
                    "s_sig_H": signal[:, 0],
                    "s_sig_L": signal[:, 1],
                    "p_class_H": probabilities[:, 0],
                    "p_class_L": probabilities[:, 1],
                    "frame_H": frames[:, 0],
                    "frame_L": frames[:, 1],
                }
                for name, value in values.items():
                    collected[name].append(value)
                keep = score > threshold
                segment_triggers.extend(
                    [float(time), float(value)]
                    for time, value in zip(
                        time_values[keep] + event_offset, score[keep]
                    )
                )
            triggers[slicer.key] = segment_triggers
            group = cache.create_group(slicer.key)
            for name, arrays in collected.items():
                group.create_dataset(name, data=np.concatenate(arrays, axis=0))
            group.attrs["event_offset"] = event_offset
    return triggers, all_scores


def cache_is_complete(path: str | os.PathLike[str]) -> bool:
    """Return whether every cache group has the complete reusable schema."""
    if not os.path.exists(path):
        return False
    try:
        with h5py.File(path, "r") as stream:
            keys = list(stream.keys())
            return bool(keys) and all(
                isinstance(stream[key], h5py.Group)
                and CACHE_DATASETS.issubset(stream[key].keys())
                for key in keys
            )
    except OSError:
        return False


def output_is_complete(
    path: str | os.PathLike[str], *, require_background: bool
) -> bool:
    """Return whether an evaluation output contains every required dataset."""
    if not os.path.exists(path):
        return False
    required = set(ZERO_LAG_OUTPUT_DATASETS)
    if require_background:
        required.update(BACKGROUND_OUTPUT_DATASETS)
    try:
        with h5py.File(path, "r") as stream:
            return required.issubset(stream.keys())
    except OSError:
        return False


def provenance_differences(
    path: str | os.PathLike[str], expected: Mapping[str, Any]
) -> list[str]:
    """Compare expected provenance with an HDF5 cache or output."""
    try:
        with h5py.File(path, "r") as stream:
            encoded = stream.attrs.get("provenance_json")
        if encoded is None:
            return ["file has no provenance_json attribute"]
        return compare_provenance(expected, json.loads(encoded))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        return [f"could not read provenance: {error}"]


def zero_lag_from_cache(
    path: str | os.PathLike[str], threshold: float
) -> tuple[dict[str, list[list[float]]], list[np.ndarray]]:
    """Rebuild zero-lag triggers from a verified cache."""
    triggers = {}
    scores = []
    with h5py.File(path, "r") as stream:
        default_offset = float(stream.attrs.get("event_offset", 0.0))
        for key in stream:
            group = stream[key]
            times = np.asarray(group["times"], dtype=np.float64)
            values = np.asarray(group["score"], dtype=np.float32)
            offset = float(group.attrs.get("event_offset", default_offset))
            keep = values > threshold
            triggers[key] = [
                [float(time), float(value)]
                for time, value in zip(times[keep] + offset, values[keep])
            ]
            scores.append(values)
    return triggers, scores


def run_timeslides_from_cache(
    path: str | os.PathLike[str],
    offsets: Sequence[float],
    *,
    score_threshold: float,
    cluster_threshold: float,
    frame_weight: float,
    frame_max_shift: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Calculate vectorized background time slides without neural inference."""
    background = []
    raw_scores = []
    livetime = 0.0
    with h5py.File(path, "r") as stream:
        for key in stream:
            group = stream[key]
            times = np.asarray(group["times"], dtype=np.float64)
            order = np.argsort(times)
            times = times[order]
            if len(times) < 2:
                continue
            step = float(np.median(np.diff(times)))
            signal_h = np.asarray(group["s_sig_H"])[order]
            signal_l = np.asarray(group["s_sig_L"])[order]
            frame_h = np.asarray(group["frame_H"])[order]
            frame_l = np.asarray(group["frame_L"])[order]
            event_offset = float(group.attrs.get("event_offset", 0.0))
            for requested in offsets:
                shift = max(1, round(requested / step))
                if shift >= len(times):
                    continue
                count = len(times) - shift
                index_h = np.arange(count)
                index_l = index_h + shift
                coherence = frame_coherence_numpy(
                    frame_h[index_h], frame_l[index_l], max_shift=frame_max_shift
                )
                score = combined_statistic_numpy(
                    signal_h[index_h], signal_l[index_l]
                ) + frame_weight * coherence
                score = np.asarray(score, dtype=np.float32)
                raw_scores.append(score)
                livetime += max(0.0, (count - 1) * step)
                keep = score > score_threshold
                candidates = [
                    [float(time), float(value)]
                    for time, value in zip(
                        times[index_h][keep] + event_offset, score[keep]
                    )
                ]
                background.extend(cluster_trigger_list(candidates, cluster_threshold))
    events = (
        np.asarray(background, dtype=np.float64)
        if background
        else np.empty((0, 2), dtype=np.float64)
    )
    values = (
        np.concatenate(raw_scores).astype(np.float32)
        if raw_scores
        else np.empty(0, dtype=np.float32)
    )
    return events, values, livetime


def build_provenance(
    *,
    checkpoints: Sequence[str | os.PathLike[str]],
    input_file: str | os.PathLike[str],
    evaluation_file: str | os.PathLike[str],
    input_content_hash: bool,
    model: Mapping[str, Any],
    preprocessing: Mapping[str, Any],
    ranking: Mapping[str, Any],
    seed: int,
    deterministic: bool,
) -> dict[str, Any]:
    """Build the complete scientific identity governing cache reuse."""
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "evaluator": evaluator_identity(),
        "checkpoints": [file_identity(path) for path in checkpoints],
        "input": file_identity(input_file, content_hash=input_content_hash),
        "evaluation_file": file_identity(
            evaluation_file, content_hash=input_content_hash
        ),
        "model": dict(model),
        "preprocessing": dict(preprocessing),
        "ranking": dict(ranking),
        "seed": int(seed),
        "deterministic": bool(deterministic),
    }


def write_zero_lag_output(
    path: str | os.PathLike[str],
    triggers: Mapping[str, Sequence[Sequence[float]]],
    scores: Sequence[np.ndarray],
    *,
    cluster_threshold: float,
    event_variance: float,
    provenance: Mapping[str, Any],
    mode: str = "w",
) -> None:
    """Write MLGWSC-compatible zero-lag output with float64 event times."""
    times, statistics, variances = cluster_triggers(
        triggers, threshold=cluster_threshold, variance=event_variance
    )
    all_values = (
        np.concatenate(scores).astype(np.float32)
        if scores
        else np.empty(0, dtype=np.float32)
    )
    with h5py.File(path, mode) as stream:
        stream.attrs["provenance_json"] = canonical_json(provenance)
        stream.create_dataset("time", data=times)
        stream.create_dataset("stat", data=statistics)
        stream.create_dataset("var", data=variances)
        stream.create_dataset("all_vals", data=all_values)


__all__ = [
    "DEFAULT_SCALE",
    "DETECTORS",
    "EnsembleInference",
    "SegmentSlicer",
    "build_provenance",
    "cache_is_complete",
    "cluster_trigger_list",
    "cluster_triggers",
    "evaluator_identity",
    "load_ensemble",
    "output_is_complete",
    "provenance_differences",
    "run_inference_and_cache",
    "run_timeslides_from_cache",
    "validate_checkpoint_configuration",
    "validate_evaluation_input",
    "write_zero_lag_output",
    "zero_lag_from_cache",
]
