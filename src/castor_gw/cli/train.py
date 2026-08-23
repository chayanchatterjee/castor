"""Paper-consistent CASTOR training command."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from castor_gw.data import PregeneratedLoaderFactory
from castor_gw.data.ml4gw import (
    ML4GWConfig,
    ML4GWDependencyError,
    ML4GWOnlineBatchProvider,
    require_ml4gw,
)
from castor_gw.models import TDSiameseModel
from castor_gw.reproducibility import directory_manifest, seed_everything
from castor_gw.training import (
    CastorTrainer,
    LinearPregeneratedCurriculum,
    TrainerConfig,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser without importing ML4GW."""
    parser = argparse.ArgumentParser(
        description="Train the paper-consistent CASTOR model."
    )
    parser.add_argument("--pregen-dir", type=Path, required=True)
    parser.add_argument("--ml4gw-data-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-epochs", type=int, default=500)
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--epochs-this-run", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--frame-weight", type=float, default=0.3)
    parser.add_argument("--frame-sigma-tokens", type=float, default=1.5)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--no-input-instance-norm", action="store_true")
    parser.add_argument("--non-deterministic", action="store_true")
    parser.add_argument("--no-dataset-sha256", action="store_true")
    parser.add_argument(
        "--pregenerated-only",
        action="store_true",
        help="Explicit ablation that disables the dominant ML4GW online stream.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device, or 'auto' to select CUDA when available.",
    )
    return parser


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the standard mixed-source paper training workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.pregenerated_only and args.ml4gw_data_dir is None:
        parser.error(
            "--ml4gw-data-dir is required for standard training; use "
            "--pregenerated-only only for the explicit ablation."
        )
    if args.epochs_this_run is not None and args.epochs_this_run <= 0:
        parser.error("--epochs-this-run must be positive.")

    deterministic = not args.non_deterministic
    seed_everything(args.seed, deterministic=deterministic)
    device = _device(args.device)
    if not args.pregenerated_only:
        try:
            require_ml4gw()
        except ML4GWDependencyError as error:
            parser.error(str(error))
    model = TDSiameseModel(
        n_detectors=2,
        sample_rate=2048,
        kernel_length=1.0,
        d_model=192,
        n_layers=6,
        n_heads=6,
        num_classes=2,
        input_instance_norm=not args.no_input_instance_norm,
    )
    loaders = PregeneratedLoaderFactory(
        args.pregen_dir,
        kernel_size=model.kernel_size,
        sample_rate=model.sample_rate,
        batch_size=128,
        snr_range=(7.0, 20.0),
        scale=32.0,
        validation_fraction=0.2,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )

    online_provider = None
    if not args.pregenerated_only:
        try:
            online_provider = ML4GWOnlineBatchProvider(
                args.ml4gw_data_dir,
                n_tokens=model.n_tokens,
                config=ML4GWConfig(
                    batch_size=128,
                    steps_per_epoch=args.steps_per_epoch,
                    mass_range=(10.0, 50.0),
                    snr_range=(7.0, 20.0),
                    seed=args.seed,
                    pin_memory=device.type == "cuda",
                ),
                device=device,
            )
        except ML4GWDependencyError as error:
            parser.error(str(error))

    content_hash = not args.no_dataset_sha256
    dataset_manifest = {
        "pregen": directory_manifest(
            args.pregen_dir,
            content_hash=content_hash,
        ),
        "ml4gw": (
            directory_manifest(
                args.ml4gw_data_dir,
                content_hash=content_hash,
            )
            if args.ml4gw_data_dir is not None and not args.pregenerated_only
            else None
        ),
    }
    curriculum = (
        LinearPregeneratedCurriculum(start=1.0, end=1.0, ramp_epochs=0)
        if args.pregenerated_only
        else LinearPregeneratedCurriculum(
            start=0.1,
            end=0.3,
            ramp_epochs=100,
        )
    )
    trainer = CastorTrainer(
        model,
        config=TrainerConfig(
            max_epochs=args.max_epochs,
            steps_per_epoch=args.steps_per_epoch,
            learning_rate=5e-4,
            weight_decay=1e-2,
            frame_weight=args.frame_weight,
            frame_sigma_tokens=args.frame_sigma_tokens,
            use_ema=not args.no_ema,
            ema_decay=0.999,
            seed=args.seed,
            deterministic=deterministic,
        ),
        curriculum=curriculum,
        pregenerated_loaders=loaders,
        online_batch_provider=online_provider,
        dataset_manifest=dataset_manifest,
        checkpoint_directory=args.checkpoint_dir,
        device=device,
    )
    if args.resume is not None:
        trainer.load_checkpoint(args.resume)
    history = trainer.fit(epochs_this_run=args.epochs_this_run)
    for record in history:
        print(
            f"epoch={record['epoch']} step={record['global_step']} "
            f"train_loss={record['train_loss']:.6f} "
            f"validation_loss={record['validation_loss']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
