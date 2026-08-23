"""Command-line interface for continuous-data CASTOR evaluation."""

from __future__ import annotations

import argparse
import gc
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch

from castor_gw.checkpoints import resolve_weight_policy
from castor_gw.evaluation import (
    DEFAULT_SCALE,
    DETECTORS,
    SegmentSlicer,
    build_provenance,
    cache_is_complete,
    load_ensemble,
    output_is_complete,
    provenance_differences,
    run_inference_and_cache,
    run_timeslides_from_cache,
    validate_checkpoint_configuration,
    validate_evaluation_input,
    write_zero_lag_output,
    zero_lag_from_cache,
)
from castor_gw.preprocessing import prewhiten_file
from castor_gw.reproducibility import canonical_json, seed_everything

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the public ``castor-eval`` argument parser."""
    parser = argparse.ArgumentParser(
        description="Evaluate CASTOR on continuous two-detector strain."
    )
    parser.add_argument("--inputfile", required=True)
    parser.add_argument("--outputfile", required=True)
    parser.add_argument("--checkpoint", required=True, nargs="+")
    parser.add_argument("--weights", choices=("auto", "ema", "raw"), default="auto")
    parser.add_argument("--cache-file", default="cached_castor.h5")
    parser.add_argument("--white", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--debug-whitened-file", default="debug_white_castor.h5")
    parser.add_argument("--whitening-segment-duration", type=float, default=4.0)
    parser.add_argument("--whitening-max-filter-duration", type=float, default=4.0)
    parser.add_argument("--low-frequency-cutoff", type=float, default=15.0)
    parser.add_argument("--bandpass-lower", type=float, default=20.0)
    parser.add_argument("--bandpass-upper", type=float)
    parser.add_argument("--slice-duration", type=float, default=1.0)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--model-sample-rate", type=int, default=2048)
    parser.add_argument("--kernel-length", type=float, default=1.0)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--no-input-instance-norm", action="store_true")
    parser.add_argument("--score-threshold", type=float, default=2.0)
    parser.add_argument("--frame-weight", type=float, default=4.0)
    parser.add_argument("--frame-max-shift", type=int, default=1)
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument("--cluster-threshold", type=float, default=0.35)
    parser.add_argument("--event-var", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--num-timeslides", type=int, default=0)
    parser.add_argument("--timeslide-step", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--non-deterministic", action="store_true")
    parser.add_argument("--no-input-sha256", action="store_true")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device; auto selects CUDA when available.",
    )
    return parser


def _device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    return requested


def _raise_provenance_error(kind: str, differences: Sequence[str]) -> None:
    detail = "\n  - ".join(differences)
    raise RuntimeError(
        f"{kind} provenance does not match this evaluation. "
        f"Rerun with --force. Differences:\n  - {detail}"
    )


def _resolved(path: str) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def _validate_path_separation(args: argparse.Namespace) -> None:
    """Prevent writable evaluation paths from aliasing protected inputs."""
    protected = {
        "inputfile": _resolved(args.inputfile),
        **{
            f"checkpoint[{index}]": _resolved(path)
            for index, path in enumerate(args.checkpoint)
        },
    }
    writable = {
        "outputfile": _resolved(args.outputfile),
        "cache_file": _resolved(args.cache_file),
    }
    if not args.white:
        writable["debug_whitened_file"] = _resolved(args.debug_whitened_file)

    roles = {**protected, **writable}
    names = list(roles)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            if roles[first] == roles[second] and (
                first in writable or second in writable
            ):
                raise ValueError(
                    f"evaluation paths must be distinct: {first} and {second} "
                    f"both resolve to {roles[first]}."
                )


def _validate_numeric_arguments(args: argparse.Namespace) -> None:
    """Reject invalid numerical settings before opening output files."""
    finite = {
        "scale": args.scale,
        "score_threshold": args.score_threshold,
        "frame_weight": args.frame_weight,
        "cluster_threshold": args.cluster_threshold,
        "event_var": args.event_var,
        "timeslide_step": args.timeslide_step,
    }
    for name, value in finite.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if args.scale == 0:
        raise ValueError("scale must be non-zero.")
    if args.frame_max_shift < 0:
        raise ValueError("frame_max_shift must be non-negative.")
    if args.cluster_threshold < 0:
        raise ValueError("cluster_threshold must be non-negative.")
    if args.event_var < 0:
        raise ValueError("event_var must be non-negative.")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if args.eval_workers < 0:
        raise ValueError("eval_workers must be non-negative.")
    if args.num_timeslides < 0 or args.timeslide_step <= 0:
        raise ValueError("time-slide count must be non-negative and step positive.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run CASTOR inference and optional vectorized time slides."""
    started = time.time()
    args = build_parser().parse_args(argv)
    _validate_path_separation(args)
    _validate_numeric_arguments(args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    deterministic = not args.non_deterministic
    seed_everything(args.seed, deterministic=deterministic)
    device = _device(args.device)
    weights = resolve_weight_policy(args.checkpoint, args.weights)

    keys, input_sample_rate, slice_length = validate_evaluation_input(
        args.inputfile,
        model_sample_rate=args.model_sample_rate,
        slice_duration=args.slice_duration,
        kernel_length=args.kernel_length,
        step_size=args.step_size,
    )

    evaluation_file = args.inputfile
    if not args.white:
        prewhiten_file(
            args.inputfile,
            args.debug_whitened_file,
            detectors=DETECTORS,
            low_frequency_cutoff=args.low_frequency_cutoff,
            segment_duration=args.whitening_segment_duration,
            max_filter_duration=args.whitening_max_filter_duration,
            bandpass_lower=args.bandpass_lower,
            bandpass_upper=args.bandpass_upper,
            force=args.force,
            input_content_hash=not args.no_input_sha256,
        )
        evaluation_file = args.debug_whitened_file
        keys, input_sample_rate, slice_length = validate_evaluation_input(
            evaluation_file,
            model_sample_rate=args.model_sample_rate,
            slice_duration=args.slice_duration,
            kernel_length=args.kernel_length,
            step_size=args.step_size,
        )

    model = {
        "n_detectors": 2,
        "sample_rate": args.model_sample_rate,
        "kernel_length": args.kernel_length,
        "d_model": args.d_model,
        "n_layers": args.n_layers,
        "n_heads": args.n_heads,
        "num_classes": 2,
        "input_instance_norm": not args.no_input_instance_norm,
        "weights": weights,
    }
    preprocessing = {
        "input_is_white": True,
        "scale": args.scale,
        "whitening_segment_duration": args.whitening_segment_duration,
        "whitening_max_filter_duration": args.whitening_max_filter_duration,
        "low_frequency_cutoff": args.low_frequency_cutoff,
        "bandpass_lower": args.bandpass_lower,
        "bandpass_upper": args.bandpass_upper,
        "slice_duration": args.slice_duration,
        "step_size": args.step_size,
    }
    ranking = {
        "name": "usr_plus_mean_centered_frame_coherence",
        "score_threshold": args.score_threshold,
        "frame_weight": args.frame_weight,
        "frame_max_shift": args.frame_max_shift,
        "cluster_threshold": args.cluster_threshold,
        "event_var": args.event_var,
        "num_timeslides": args.num_timeslides,
        "timeslide_step": args.timeslide_step,
    }
    provenance = build_provenance(
        checkpoints=args.checkpoint,
        input_file=args.inputfile,
        evaluation_file=evaluation_file,
        input_content_hash=not args.no_input_sha256,
        model=model,
        preprocessing=preprocessing,
        ranking=ranking,
        seed=args.seed,
        deterministic=deterministic,
    )
    validate_checkpoint_configuration(
        args.checkpoint,
        architecture={
            "n_detectors": 2,
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "num_classes": 2,
            "input_instance_norm": not args.no_input_instance_norm,
        },
        training={
            "sample_rate": float(args.model_sample_rate),
            "kernel_length": float(args.kernel_length),
            "pregen_scale": float(args.scale),
        },
    )

    run_inference = True
    if os.path.exists(args.cache_file) and not args.force:
        if not cache_is_complete(args.cache_file):
            raise RuntimeError("cache is incomplete; rerun with --force.")
        differences = provenance_differences(args.cache_file, provenance)
        if differences:
            _raise_provenance_error("cache", differences)
        run_inference = False

    inference = None
    if run_inference:
        model_kwargs = {name: value for name, value in model.items() if name != "weights"}
        inference = load_ensemble(
            args.checkpoint,
            device=device,
            weight_policy=weights,
            model_kwargs=model_kwargs,
        )
        slicers = [
            SegmentSlicer(
                evaluation_file,
                key,
                step_size=args.step_size,
                slice_length=slice_length,
            )
            for key in keys
        ]
        triggers, scores = run_inference_and_cache(
            slicers,
            inference,
            args.cache_file,
            device=device,
            threshold=args.score_threshold,
            workers=args.eval_workers,
            batch_size=args.batch_size,
            model_sample_rate=args.model_sample_rate,
            input_sample_rate=input_sample_rate,
            kernel_length=args.kernel_length,
            scale=args.scale,
            frame_weight=args.frame_weight,
            frame_max_shift=args.frame_max_shift,
            provenance=provenance,
        )
        write_zero_lag_output(
            args.outputfile,
            triggers,
            scores,
            cluster_threshold=args.cluster_threshold,
            event_variance=args.event_var,
            provenance=provenance,
        )
    elif not os.path.exists(args.outputfile):
        triggers, scores = zero_lag_from_cache(args.cache_file, args.score_threshold)
        write_zero_lag_output(
            args.outputfile,
            triggers,
            scores,
            cluster_threshold=args.cluster_threshold,
            event_variance=args.event_var,
            provenance=provenance,
            mode="x",
        )
    else:
        differences = provenance_differences(args.outputfile, provenance)
        if differences:
            _raise_provenance_error("output", differences)
        if not output_is_complete(
            args.outputfile, require_background=bool(args.num_timeslides)
        ):
            triggers, scores = zero_lag_from_cache(
                args.cache_file, args.score_threshold
            )
            write_zero_lag_output(
                args.outputfile,
                triggers,
                scores,
                cluster_threshold=args.cluster_threshold,
                event_variance=args.event_var,
                provenance=provenance,
            )

    if args.num_timeslides:
        del inference
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        offsets = [
            (index + 1) * args.timeslide_step for index in range(args.num_timeslides)
        ]
        events, values, livetime = run_timeslides_from_cache(
            args.cache_file,
            offsets,
            score_threshold=args.score_threshold,
            cluster_threshold=args.cluster_threshold,
            frame_weight=args.frame_weight,
            frame_max_shift=args.frame_max_shift,
        )
        with h5py.File(args.outputfile, "a") as stream:
            stream.attrs["T_bg_seconds"] = livetime
            stream.attrs["timeslide_offsets_seconds"] = np.asarray(
                offsets, dtype=np.float64
            )
            stream.attrs["provenance_json"] = canonical_json(provenance)
            for name in ("bg_time", "bg_stat", "bg_all_vals"):
                if name in stream:
                    del stream[name]
            stream.create_dataset("bg_time", data=events[:, 0])
            stream.create_dataset(
                "bg_stat",
                data=(events[:, 1].astype(np.float32) if len(events) else np.empty(0, np.float32)),
            )
            stream.create_dataset("bg_all_vals", data=values)

    LOGGER.info("CASTOR evaluation completed in %.1f s", time.time() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
