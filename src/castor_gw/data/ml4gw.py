"""Online ML4GW background loading, injection, and whitening for CASTOR."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from castor_gw.data.batches import TrainingBatch
from castor_gw.models.castor import CLASS_INDEX
from castor_gw.reproducibility import seed_worker
from castor_gw.training.losses import estimate_merger_tokens

ONLINE_SEED_OFFSET = 101
EPOCH_SEED_STRIDE = 1009
_HDF5_SUFFIXES = frozenset({".h5", ".hdf", ".hdf5"})


class ML4GWDependencyError(ImportError):
    """Raised when the online training dependency is unavailable."""


def require_ml4gw() -> SimpleNamespace:
    """Import the ML4GW training stack or give an actionable installation error."""
    try:
        from ml4gw import distributions, gw, transforms, waveforms
        from ml4gw.dataloading import (
            ChunkedTimeSeriesDataset,
            Hdf5TimeSeriesDataset,
        )
        from ml4gw.utils.slicing import sample_kernels
    except (ImportError, ModuleNotFoundError) as error:
        raise ML4GWDependencyError(
            "Online CASTOR training requires ML4GW. Install the full training "
            "dependencies with `pip install \"castor-gw[training]\"`."
        ) from error

    return SimpleNamespace(
        distributions=distributions,
        gw=gw,
        transforms=transforms,
        waveforms=waveforms,
        ChunkedTimeSeriesDataset=ChunkedTimeSeriesDataset,
        Hdf5TimeSeriesDataset=Hdf5TimeSeriesDataset,
        sample_kernels=sample_kernels,
    )


def _positive_integer(value: int, name: str) -> int:
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _finite_real(value: float, name: str) -> float:
    if (
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite real number.")
    return float(value)


@dataclass(frozen=True, slots=True)
class ML4GWConfig:
    """Paper-run online generation, injection, and whitening settings."""

    ifos: tuple[str, str] = ("H1", "L1")
    sample_rate: int = 2048
    kernel_length: float = 1.0
    fduration: float = 2.0
    psd_length: float = 16.0
    fftlength: float = 2.0
    highpass: float = 20.0
    chunk_length: float = 128.0
    reads_per_chunk: int = 40
    batch_size: int = 128
    steps_per_epoch: int = 50
    waveform_probability: float = 0.5
    waveform_duration: float = 8.0
    f_min: float = 20.0
    f_max: float | None = None
    f_ref: float = 20.0
    mass_range: tuple[float, float] = (10.0, 50.0)
    snr_range: tuple[float, float] = (7.0, 20.0)
    seed: int = 2026
    num_workers: int = 2
    pin_memory: bool = True

    def __post_init__(self) -> None:
        if len(self.ifos) != 2 or not all(self.ifos):
            raise ValueError("ifos must name exactly two detectors.")
        for name in (
            "sample_rate",
            "reads_per_chunk",
            "batch_size",
            "steps_per_epoch",
        ):
            _positive_integer(getattr(self, name), name)
        if (
            not isinstance(self.num_workers, Integral)
            or isinstance(self.num_workers, bool)
            or self.num_workers < 0
        ):
            raise ValueError("num_workers must be a non-negative integer.")
        for name in (
            "kernel_length",
            "fduration",
            "psd_length",
            "fftlength",
            "highpass",
            "chunk_length",
            "waveform_duration",
            "f_min",
            "f_ref",
        ):
            if _finite_real(getattr(self, name), name) <= 0.0:
                raise ValueError(f"{name} must be positive.")
        probability = _finite_real(
            self.waveform_probability,
            "waveform_probability",
        )
        if not 0.0 <= probability <= 1.0:
            raise ValueError("waveform_probability must be between zero and one.")
        self._validate_range(self.mass_range, "mass_range", positive=True)
        self._validate_range(self.snr_range, "snr_range", positive=False)
        if self.f_max is not None:
            f_max = _finite_real(self.f_max, "f_max")
            if f_max <= self.f_min:
                raise ValueError("f_max must be greater than f_min.")

    @staticmethod
    def _validate_range(
        values: tuple[float, float],
        name: str,
        *,
        positive: bool,
    ) -> None:
        if not isinstance(values, (tuple, list)) or len(values) != 2:
            raise ValueError(f"{name} must contain two bounds.")
        lower = _finite_real(values[0], name)
        upper = _finite_real(values[1], name)
        minimum = 0.0 if not positive else float.fromhex("0x0.0000000000001p-1022")
        if lower < minimum or upper < lower:
            raise ValueError(f"{name} contains invalid bounds.")

    @property
    def kernel_size(self) -> int:
        return int(self.kernel_length * self.sample_rate)

    @property
    def window_size(self) -> int:
        return self.kernel_size + int(self.fduration * self.sample_rate)

    @property
    def psd_size(self) -> int:
        return int(self.psd_length * self.sample_rate)

    def to_dict(self) -> dict[str, Any]:
        """Return complete online preprocessing settings for checkpoints."""
        result = asdict(self)
        result["ifos"] = list(self.ifos)
        result["mass_range"] = list(self.mass_range)
        result["snr_range"] = list(self.snr_range)
        result.update(
            {
                "kind": "ml4gw",
                "kernel_size": self.kernel_size,
                "window_size": self.window_size,
                "psd_size": self.psd_size,
                "loader_seed_offset": ONLINE_SEED_OFFSET,
                "epoch_seed_stride": EPOCH_SEED_STRIDE,
            }
        )
        return result


def ml4gw_loader_seed(seed: int, *, epoch: int) -> int:
    """Return the validated source's online-loader seed for an epoch."""
    if (
        not isinstance(seed, Integral)
        or isinstance(seed, bool)
        or not isinstance(epoch, Integral)
        or isinstance(epoch, bool)
        or epoch < 0
    ):
        raise ValueError("seed and epoch must be valid integers.")
    return int(seed) + ONLINE_SEED_OFFSET + EPOCH_SEED_STRIDE * int(epoch)


def component_masses_to_chirp_mass_ratio(
    mass_a: torch.Tensor,
    mass_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Order component masses and convert them to ML4GW CBC parameters."""
    if mass_a.shape != mass_b.shape:
        raise ValueError("Component-mass tensors must have identical shapes.")
    if bool(((mass_a <= 0) | (mass_b <= 0)).any().item()):
        raise ValueError("Component masses must be positive.")
    mass_1 = torch.maximum(mass_a, mass_b)
    mass_2 = torch.minimum(mass_a, mass_b)
    chirp_mass = (mass_1 * mass_2) ** 0.6 / (mass_1 + mass_2) ** 0.2
    mass_ratio = mass_2 / mass_1
    return chirp_mass, mass_ratio, mass_1, mass_2


class ML4GWOnlineBatchProvider:
    """Generate the dominant online training stream used by the paper run."""

    def __init__(
        self,
        data_directory: str | Path,
        *,
        n_tokens: int,
        config: ML4GWConfig,
        device: str | torch.device,
    ) -> None:
        self.modules = require_ml4gw()
        self.config = config
        self.device = torch.device(device)
        self.n_tokens = _positive_integer(n_tokens, "n_tokens")
        self.data_directory = Path(data_directory)
        if not self.data_directory.is_dir():
            raise NotADirectoryError(
                f"ML4GW background directory does not exist: {self.data_directory}"
            )
        self.source_files = tuple(
            sorted(
                path
                for path in self.data_directory.iterdir()
                if path.is_file() and path.suffix.lower() in _HDF5_SUFFIXES
            )
        )
        if not self.source_files:
            raise RuntimeError(
                f"No HDF5 background files found in {self.data_directory}"
            )

        transforms = self.modules.transforms
        self.spectral_density = transforms.SpectralDensity(
            config.sample_rate,
            config.fftlength,
            average="median",
            fast=False,
        ).to(self.device)
        self.whitener = transforms.Whiten(
            config.fduration,
            config.sample_rate,
            highpass=config.highpass,
        ).to(self.device)
        detector_tensors, detector_vertices = self.modules.gw.get_ifo_geometry(
            *config.ifos
        )
        self.detector_tensors = detector_tensors.to(self.device)
        self.detector_vertices = detector_vertices.to(self.device)

        nyquist = config.sample_rate / 2
        f_max = config.f_max or nyquist
        waveform_samples = int(config.waveform_duration * config.sample_rate)
        self.frequencies = torch.linspace(
            0,
            nyquist,
            waveform_samples // 2 + 1,
            device=self.device,
        )
        self.frequency_mask = (
            (self.frequencies >= config.f_min) & (self.frequencies < f_max)
        )
        distributions = self.modules.distributions
        self.parameter_distributions = {
            "chirp_mass": torch.distributions.Uniform(5, 50),
            "mass_ratio": torch.distributions.Uniform(0.125, 0.999),
            "chi1": torch.distributions.Uniform(-0.999, 0.999),
            "chi2": torch.distributions.Uniform(-0.999, 0.999),
            "distance": distributions.PowerLaw(100, 1000, 2),
            "phic": distributions.DeltaFunction(0),
            "inclination": distributions.Sine(),
        }
        self.declination = distributions.Cosine()
        self.polarization = torch.distributions.Uniform(0, torch.pi)
        self.phase = torch.distributions.Uniform(-torch.pi, torch.pi)
        self.approximant = self.modules.waveforms.cbc.IMRPhenomD().to(
            self.device
        )
        self._generator = torch.Generator()
        self._loader = None
        self._iterator = None

    def to_config(self) -> dict[str, Any]:
        """Return checkpointed settings, excluding identity tracked separately."""
        return self.config.to_dict()

    def start_epoch(self, epoch: int) -> None:
        """Reset the online background stream to its deterministic epoch seed."""
        self._generator.manual_seed(
            ml4gw_loader_seed(self.config.seed, epoch=epoch)
        )
        if self._loader is None:
            self._loader = self._build_loader()
        self._iterator = iter(self._loader)

    def _build_loader(self) -> DataLoader:
        """Construct the cached HDF5/chunked background loader once."""
        batches_per_epoch = self.config.steps_per_epoch
        batches_per_chunk = max(1, batches_per_epoch // 10)
        chunks_per_epoch = max(1, batches_per_epoch // batches_per_chunk)
        dataset = self.modules.Hdf5TimeSeriesDataset(
            fnames=self.source_files,
            channels=self.config.ifos,
            kernel_size=int(self.config.chunk_length * self.config.sample_rate),
            batch_size=self.config.reads_per_chunk,
            batches_per_epoch=chunks_per_epoch,
            coincident=False,
        )
        chunked = self.modules.ChunkedTimeSeriesDataset(
            dataset,
            kernel_size=self.config.window_size + self.config.psd_size,
            batch_size=self.config.batch_size,
            batches_per_chunk=batches_per_chunk,
            coincident=False,
        )
        return DataLoader(
            chunked,
            batch_size=None,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            worker_init_fn=seed_worker,
            generator=self._generator,
        )

    def __call__(self) -> TrainingBatch:
        """Return one injected, whitened online batch."""
        if self._iterator is None:
            raise RuntimeError("start_epoch must be called before drawing batches.")
        try:
            batch = next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._loader)
            batch = next(self._iterator)
        return self.augment(batch.to(self.device, non_blocking=True).float())

    def _sample_snrs(self, count: int) -> torch.Tensor:
        if count == 0:
            return torch.zeros((0,), device=self.device)
        lower, upper = self.config.snr_range
        return lower + (upper - lower) * torch.rand(
            (count,), device=self.device
        )

    def generate_waveforms(
        self,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate frequency-domain CBCs and return aligned time series."""
        mask = (
            torch.rand((batch_size,), device=self.device)
            < self.config.waveform_probability
        )
        count = int(mask.sum().item())
        if count == 0:
            zeros = torch.zeros(
                (0, int(self.config.waveform_duration * self.config.sample_rate)),
                device=self.device,
            )
            return zeros, zeros, mask, torch.zeros((0,), device=self.device)

        parameters = {
            name: distribution.sample((count,)).to(self.device)
            for name, distribution in self.parameter_distributions.items()
        }
        mass_low, mass_high = self.config.mass_range
        mass_a = torch.empty(count, device=self.device).uniform_(
            mass_low, mass_high
        )
        mass_b = torch.empty(count, device=self.device).uniform_(
            mass_low, mass_high
        )
        chirp_mass, mass_ratio, _, _ = component_masses_to_chirp_mass_ratio(
            mass_a,
            mass_b,
        )
        parameters["chirp_mass"] = chirp_mass
        parameters["mass_ratio"] = mass_ratio
        cross, plus = self.approximant(
            f=self.frequencies[self.frequency_mask],
            f_ref=self.config.f_ref,
            **parameters,
        )
        shape = (cross.shape[0], len(self.frequencies))
        cross_spectrum = torch.zeros(
            shape, dtype=cross.dtype, device=self.device
        )
        plus_spectrum = torch.zeros(
            shape, dtype=cross.dtype, device=self.device
        )
        cross_spectrum[:, self.frequency_mask] = cross
        plus_spectrum[:, self.frequency_mask] = plus
        cross_time = torch.fft.irfft(cross_spectrum) * self.config.sample_rate
        plus_time = torch.fft.irfft(plus_spectrum) * self.config.sample_rate
        ringdown_size = int(0.5 * self.config.sample_rate)
        cross_time = torch.roll(cross_time, -ringdown_size, dims=-1)
        plus_time = torch.roll(plus_time, -ringdown_size, dims=-1)
        return cross_time, plus_time, mask, self._sample_snrs(count)

    def project_waveforms(
        self,
        cross: torch.Tensor,
        plus: torch.Tensor,
    ) -> torch.Tensor:
        """Project polarizations onto the configured detector network."""
        count = cross.size(0)
        if count == 0:
            return torch.zeros(
                (0, len(self.config.ifos), cross.size(-1)),
                device=self.device,
            )
        return self.modules.gw.compute_observed_strain(
            dec=self.declination.sample((count,)).to(self.device),
            psi=self.polarization.sample((count,)).to(self.device),
            phi=self.phase.sample((count,)).to(self.device),
            detector_tensors=self.detector_tensors,
            detector_vertices=self.detector_vertices,
            sample_rate=self.config.sample_rate,
            cross=cross,
            plus=plus,
        )

    def rescale_snrs(
        self,
        responses: torch.Tensor,
        psd: torch.Tensor,
        target_snrs: torch.Tensor,
    ) -> torch.Tensor:
        """Reweight projected responses to target network SNRs."""
        if responses.numel() == 0:
            return responses
        frequency_bins = responses.size(-1) // 2 + 1
        if psd.size(-1) != frequency_bins:
            psd = F.interpolate(
                psd,
                size=(frequency_bins,),
                mode="linear",
                align_corners=False,
            )
        return self.modules.gw.reweight_snrs(
            responses=responses.double(),
            target_snrs=target_snrs,
            psd=psd,
            sample_rate=self.config.sample_rate,
            highpass=self.config.highpass,
        ).to(self.device)

    def sample_waveforms(self, responses: torch.Tensor) -> torch.Tensor:
        """Place mergers inside the whitening window as in the paper run."""
        if responses.numel() == 0:
            return responses
        responses = responses[:, :, -self.config.window_size :]
        responses = F.pad(responses, [0, self.config.window_size // 2])
        return self.modules.sample_kernels(
            responses,
            self.config.window_size,
            coincident=True,
        )

    @torch.no_grad()
    def augment(self, batch: torch.Tensor) -> TrainingBatch:
        """Inject, whiten, classify, and localize one background batch."""
        batch_size, detectors, _ = batch.shape
        background, strain = torch.split(
            batch,
            [self.config.psd_size, self.config.window_size],
            dim=-1,
        )
        psd = self.spectral_density(background.double())
        cross, plus, mask, target_snrs = self.generate_waveforms(batch_size)
        responses = self.project_waveforms(cross, plus)
        clean = torch.zeros_like(strain)
        if responses.numel() > 0:
            responses = self.rescale_snrs(responses, psd[mask], target_snrs)
            responses = self.sample_waveforms(responses)
            strain[mask] += responses.float()
            clean[mask] += responses.float()
        strain = self.whitener(strain, psd)
        clean = self.whitener(clean, psd)

        class_idx = torch.full(
            (batch_size, detectors),
            CLASS_INDEX["gauss_noise"],
            dtype=torch.long,
            device=self.device,
        )
        if responses.numel() > 0:
            class_idx[mask] = CLASS_INDEX["signal"]
        merger_token = estimate_merger_tokens(clean, self.n_tokens)
        merger_token = torch.where(
            class_idx == CLASS_INDEX["signal"],
            merger_token,
            torch.full_like(merger_token, -1),
        )
        return TrainingBatch(
            strain=strain,
            class_idx=class_idx,
            merger_token=merger_token,
            source="ml4gw",
        )
