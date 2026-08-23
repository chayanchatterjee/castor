"""Deterministic DataLoader construction for pregenerated CASTOR data."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from castor_gw.data.pregenerated import (
    PREGENERATED_SCALE,
    PregeneratedPairDataset,
)
from castor_gw.reproducibility import seed_worker

TRAINING_SEED_OFFSET = 202
VALIDATION_SEED_OFFSET = 303
EPOCH_SEED_STRIDE = 1009


def pregenerated_loader_seed(
    seed: int,
    *,
    group_name: str,
    epoch: int = 0,
) -> int:
    """Return the paper-run sampler seed for one dataset group and epoch."""
    if not isinstance(seed, Integral) or isinstance(seed, bool):
        raise TypeError("seed must be an integer.")
    if not isinstance(epoch, Integral) or isinstance(epoch, bool):
        raise TypeError("epoch must be a non-negative integer.")
    epoch = int(epoch)
    if epoch < 0:
        raise ValueError("epoch must be a non-negative integer.")
    if group_name == "training":
        return int(seed) + TRAINING_SEED_OFFSET + EPOCH_SEED_STRIDE * epoch
    if group_name == "validation":
        return int(seed) + VALIDATION_SEED_OFFSET
    raise ValueError("group_name must be 'training' or 'validation'.")


class PregeneratedLoaderFactory:
    """Cache pregenerated tensors and build deterministically seeded loaders."""

    def __init__(
        self,
        directory: str | Path,
        *,
        kernel_size: int,
        sample_rate: int,
        batch_size: int,
        snr_range: tuple[float, float] = (8.0, 30.0),
        scale: float = PREGENERATED_SCALE,
        validation_fraction: float = 0.2,
        seed: int = 2026,
        pin_memory: bool = True,
    ) -> None:
        if not isinstance(batch_size, Integral) or isinstance(batch_size, bool):
            raise TypeError("batch_size must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        self.directory = Path(directory)
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.batch_size = int(batch_size)
        self.snr_range = snr_range
        self.scale = scale
        self.validation_fraction = validation_fraction
        self.seed = int(seed)
        self.pin_memory = bool(pin_memory)
        self._training_dataset: PregeneratedPairDataset | None = None
        self._validation_dataset: PregeneratedPairDataset | None = None

    def _dataset(self, group_name: str) -> PregeneratedPairDataset:
        if group_name == "training":
            if self._training_dataset is None:
                self._training_dataset = PregeneratedPairDataset(
                    self.directory,
                    group_name="training",
                    kernel_size=self.kernel_size,
                    sample_rate=self.sample_rate,
                    snr_range=self.snr_range,
                    scale=self.scale,
                    random_seed=self.seed,
                    deterministic_snr=False,
                )
            return self._training_dataset
        if group_name == "validation":
            if self._validation_dataset is None:
                self._validation_dataset = PregeneratedPairDataset(
                    self.directory,
                    group_name="validation",
                    kernel_size=self.kernel_size,
                    sample_rate=self.sample_rate,
                    snr_range=self.snr_range,
                    scale=self.scale,
                    random_seed=self.seed,
                    fraction=self.validation_fraction,
                    deterministic_snr=True,
                )
            return self._validation_dataset
        raise ValueError("group_name must be 'training' or 'validation'.")

    def training(self, epoch: int) -> DataLoader:
        """Create the shuffled, drop-last training loader for an epoch."""
        generator = torch.Generator().manual_seed(
            pregenerated_loader_seed(
                self.seed,
                group_name="training",
                epoch=epoch,
            )
        )
        return DataLoader(
            self._dataset("training"),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=self.pin_memory,
            drop_last=True,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    def validation(self) -> DataLoader:
        """Create the fixed-order deterministic validation loader."""
        generator = torch.Generator().manual_seed(
            pregenerated_loader_seed(
                self.seed,
                group_name="validation",
            )
        )
        return DataLoader(
            self._dataset("validation"),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=self.pin_memory,
            drop_last=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )

    def to_config(self) -> dict[str, object]:
        """Return preprocessing and loader settings for checkpoint identity."""
        return {
            "kernel_size": int(self.kernel_size),
            "sample_rate": int(self.sample_rate),
            "batch_size": self.batch_size,
            "snr_range": [float(value) for value in self.snr_range],
            "scale": float(self.scale),
            "validation_fraction": float(self.validation_fraction),
            "seed": self.seed,
            "pin_memory": self.pin_memory,
            "num_workers": 0,
            "training_seed_offset": TRAINING_SEED_OFFSET,
            "validation_seed_offset": VALIDATION_SEED_OFFSET,
            "epoch_seed_stride": EPOCH_SEED_STRIDE,
        }
