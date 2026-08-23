"""Load and prepare PyCBC-whitened pregenerated CASTOR examples."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from castor_gw.models.castor import CLASS_INDEX
from castor_gw.training.losses import estimate_merger_tokens

PREGENERATED_SCALE = 32.0
_HDF5_SUFFIXES = frozenset({".h5", ".hdf", ".hdf5"})


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer.")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def _finite_real(value: float, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise TypeError(f"{name} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number.")
    return result


def center_crop_or_pad_array(
    values: np.ndarray,
    target_length: int,
) -> np.ndarray:
    """Center-crop or zero-pad the final axis using the paper convention."""
    target_length = _positive_integer(target_length, "target_length")
    values = np.asarray(values)
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("values must have a non-empty final dimension.")

    current_length = values.shape[-1]
    if current_length == target_length:
        return values
    if current_length > target_length:
        start = (current_length - target_length) // 2
        return values[..., start : start + target_length]

    output = np.zeros(
        values.shape[:-1] + (target_length,),
        dtype=values.dtype,
    )
    start = (target_length - current_length) // 2
    output[..., start : start + current_length] = values
    return output


def center_crop_or_pad_tensor(
    values: torch.Tensor,
    target_length: int,
) -> torch.Tensor:
    """Torch equivalent of :func:`center_crop_or_pad_array`."""
    target_length = _positive_integer(target_length, "target_length")
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor.")
    if values.ndim == 0 or values.shape[-1] == 0:
        raise ValueError("values must have a non-empty final dimension.")

    current_length = values.shape[-1]
    if current_length == target_length:
        return values
    if current_length > target_length:
        start = (current_length - target_length) // 2
        return values[..., start : start + target_length]

    output = values.new_zeros(values.shape[:-1] + (target_length,))
    start = (target_length - current_length) // 2
    output[..., start : start + current_length] = values
    return output


class PregeneratedPairDataset(
    Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
):
    """Load paired H1/L1 waveforms and noise from generated HDF5 files.

    Each HDF5 group contains ``waveforms`` and ``noises`` arrays shaped
    ``(examples, detectors, samples)``. Following the paper-run indexing,
    indices below the waveform count are injected signals and subsequent
    indices are pure noise. Both detector labels are identical.
    """

    def __init__(
        self,
        directory: str | Path,
        group_name: str,
        kernel_size: int,
        sample_rate: int = 2048,
        snr_range: tuple[float, float] = (8.0, 30.0),
        scale: float = PREGENERATED_SCALE,
        random_seed: int = 0,
        fraction: float = 1.0,
        deterministic_snr: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(group_name, str) or not group_name:
            raise ValueError("group_name must be a non-empty string.")
        self.group_name = group_name
        self.kernel_size = _positive_integer(kernel_size, "kernel_size")
        self.sample_rate = _positive_integer(sample_rate, "sample_rate")

        if not isinstance(snr_range, (tuple, list)) or len(snr_range) != 2:
            raise ValueError("snr_range must contain lower and upper bounds.")
        self.snr_low = _finite_real(snr_range[0], "snr_range")
        self.snr_high = _finite_real(snr_range[1], "snr_range")
        if self.snr_low < 0.0 or self.snr_high < self.snr_low:
            raise ValueError(
                "snr_range must satisfy 0 <= lower <= upper."
            )

        self.scale = _finite_real(scale, "scale")
        if self.scale <= 0.0:
            raise ValueError("scale must be positive.")
        self.fraction = _finite_real(fraction, "fraction")
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError("fraction must satisfy 0 < fraction <= 1.")
        if not isinstance(random_seed, Integral) or isinstance(random_seed, bool):
            raise TypeError("random_seed must be an integer.")
        self.random_seed = int(random_seed)
        self.deterministic_snr = bool(deterministic_snr)
        self._subset_rng = np.random.default_rng(self.random_seed)

        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Dataset directory does not exist: {directory}")
        self.source_files = tuple(
            sorted(
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() in _HDF5_SUFFIXES
            )
        )
        if not self.source_files:
            raise RuntimeError(f"No HDF5 files found in {directory}")

        waveform_parts: list[np.ndarray] = []
        noise_parts: list[np.ndarray] = []
        raw_sample_length: int | None = None
        for path in self.source_files:
            waveforms, noises = self._read_file(path)
            if raw_sample_length is None:
                raw_sample_length = waveforms.shape[-1]
            if (
                waveforms.shape[-1] != raw_sample_length
                or noises.shape[-1] != raw_sample_length
            ):
                raise ValueError(
                    "All waveform and noise sample lengths must agree; "
                    f"found incompatible arrays in {path}."
                )
            waveform_parts.append(waveforms)
            noise_parts.append(noises)

        waveforms_array = np.concatenate(waveform_parts, axis=0)
        noises_array = np.concatenate(noise_parts, axis=0)
        if self.fraction < 1.0:
            waveforms_array = self._subsample(waveforms_array)
            noises_array = self._subsample(noises_array)

        waveforms_array = center_crop_or_pad_array(
            waveforms_array,
            self.kernel_size,
        )
        noises_array = center_crop_or_pad_array(
            noises_array,
            self.kernel_size,
        )
        self.waveforms = torch.from_numpy(waveforms_array)
        self.noises = torch.from_numpy(noises_array)
        self.n_waveforms = int(self.waveforms.shape[0])
        self.n_noises = int(self.noises.shape[0])
        self.n_detectors = int(self.noises.shape[1])
        self.n_samples = int(self.noises.shape[-1])

        if self.n_noises < self.n_waveforms:
            warnings.warn(
                "There are fewer noise rows than waveforms; signal rows will "
                "reuse noise cyclically.",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.n_noises < 2 * self.n_waveforms:
            warnings.warn(
                "The historical indexing convention provides fewer pure-noise "
                "rows than signal rows.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _read_file(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        with h5py.File(path, "r") as source:
            if self.group_name not in source:
                raise OSError(
                    f"Group {self.group_name!r} is missing from {path}."
                )
            group = source[self.group_name]
            for name in ("waveforms", "noises"):
                if name not in group:
                    raise OSError(
                        f"Dataset {name!r} is missing from "
                        f"group {self.group_name!r} in {path}."
                    )
            waveforms = np.asarray(group["waveforms"], dtype=np.float32)
            noises = np.asarray(group["noises"], dtype=np.float32)

        for name, values in (("waveforms", waveforms), ("noises", noises)):
            if values.ndim != 3:
                raise ValueError(
                    f"{name} in {path} must have shape "
                    "(examples, detectors, samples)."
                )
            if 0 in values.shape:
                raise ValueError(f"{name} in {path} must not be empty.")
            if values.shape[1] != 2:
                raise ValueError(
                    f"{name} in {path} must contain exactly two detectors."
                )
        if waveforms.shape[1:] != noises.shape[1:]:
            if waveforms.shape[-1] != noises.shape[-1]:
                raise ValueError(
                    "Waveform and noise sample lengths must agree in "
                    f"{path}."
                )
            raise ValueError(
                f"Waveform and noise detector shapes must agree in {path}."
            )
        return waveforms, noises

    def _subsample(self, values: np.ndarray) -> np.ndarray:
        count = max(1, int(round(values.shape[0] * self.fraction)))
        indices = np.sort(
            self._subset_rng.choice(values.shape[0], size=count, replace=False)
        )
        return values[indices]

    def __len__(self) -> int:
        """Return the historical noise-pool-driven sample count."""
        return max(self.n_noises, self.n_waveforms)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return scaled strain, detector class indices, and clean signal."""
        if not isinstance(index, Integral) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer.")
        index = int(index)
        if index < 0 or index >= len(self):
            raise IndexError(index)

        noise = self.noises[index % self.n_noises]
        if index < self.n_waveforms:
            if self.deterministic_snr:
                rng = np.random.default_rng(
                    np.random.SeedSequence([self.random_seed, index])
                )
                snr = float(rng.uniform(self.snr_low, self.snr_high))
            else:
                snr = float(
                    torch.empty(1).uniform_(self.snr_low, self.snr_high).item()
                )
            waveform = self.waveforms[index]
            clean = snr * waveform / self.scale
            strain = (noise + snr * waveform) / self.scale
            class_index = CLASS_INDEX["signal"]
        else:
            strain = noise / self.scale
            clean = torch.zeros_like(strain)
            class_index = CLASS_INDEX["gauss_noise"]

        class_idx = torch.full(
            (self.n_detectors,),
            class_index,
            dtype=torch.long,
        )
        return strain.float(), class_idx, clean.float()


@dataclass(frozen=True, slots=True)
class PreparedPregeneratedBatch:
    """A device-ready pregenerated batch and its frame-localization labels."""

    strain: torch.Tensor
    class_idx: torch.Tensor
    merger_token: torch.Tensor
    source: str = "pregen"


def prepare_pregenerated_batch(
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    device: str | torch.device,
    kernel_size: int,
    n_tokens: int,
    smooth_kernel: int = 5,
    non_blocking: bool = False,
) -> PreparedPregeneratedBatch:
    """Move, resize, and label one pregenerated training batch."""
    if not isinstance(batch, (tuple, list)) or len(batch) != 3:
        raise ValueError("batch must contain strain, class_idx, and clean tensors.")
    strain, class_idx, clean = batch
    if not all(isinstance(value, torch.Tensor) for value in batch):
        raise TypeError("Every pregenerated batch value must be a tensor.")
    if strain.ndim != 3 or clean.shape != strain.shape:
        raise ValueError(
            "strain and clean must share shape (batch, detectors, samples)."
        )
    if tuple(class_idx.shape) != tuple(strain.shape[:2]):
        raise ValueError(
            "class_idx must match the batch and detector dimensions."
        )
    if class_idx.is_floating_point() or class_idx.is_complex():
        raise ValueError("class_idx must use an integer dtype.")
    if class_idx.numel() and not bool(
        (
            (class_idx == CLASS_INDEX["signal"])
            | (class_idx == CLASS_INDEX["gauss_noise"])
        ).all().item()
    ):
        raise ValueError("class_idx values must be valid CASTOR class indices.")

    strain = center_crop_or_pad_tensor(
        strain.to(device=device, non_blocking=non_blocking).float(),
        kernel_size,
    )
    clean = center_crop_or_pad_tensor(
        clean.to(device=device, non_blocking=non_blocking).float(),
        kernel_size,
    )
    class_idx = class_idx.to(
        device=device,
        dtype=torch.long,
        non_blocking=non_blocking,
    )
    merger_token = estimate_merger_tokens(
        clean,
        n_tokens=n_tokens,
        smooth_kernel=smooth_kernel,
    )
    merger_token = torch.where(
        class_idx == CLASS_INDEX["signal"],
        merger_token,
        torch.full_like(merger_token, -1),
    )
    return PreparedPregeneratedBatch(
        strain=strain,
        class_idx=class_idx,
        merger_token=merger_token,
    )
