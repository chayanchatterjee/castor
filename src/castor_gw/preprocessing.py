"""PyCBC whitening used by the CASTOR continuous-data evaluator."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import h5py
import numpy as np

from castor_gw.reproducibility import canonical_json, file_identity


def _pycbc_modules():
    try:
        import pycbc.psd
        import pycbc.types
        from pycbc.filter import highpass_fir, lowpass_fir
    except ModuleNotFoundError as error:
        raise RuntimeError(
            'Whitening requires PyCBC. Install with pip install "castor-gw[evaluation]" '
            "or use --white with an already-whitened input file."
        ) from error
    return pycbc.psd, pycbc.types, highpass_fir, lowpass_fir


def whiten(
    strain: np.ndarray,
    *,
    delta_t: float,
    segment_duration: float = 4.0,
    max_filter_duration: float = 4.0,
    low_frequency_cutoff: float = 15.0,
    bandpass_lower: float | None = 20.0,
    bandpass_upper: float | None = None,
    **psd_kwargs: Any,
) -> np.ndarray:
    """Whiten one strain segment using the paper's PyCBC convention."""
    pycbc_psd, pycbc_types, highpass_fir, lowpass_fir = _pycbc_modules()
    if strain.ndim != 1:
        raise ValueError("whiten expects one-dimensional strain.")
    series = pycbc_types.TimeSeries(strain, delta_t=delta_t)
    duration = len(series) / float(series.sample_rate)
    psd_duration = min(float(segment_duration), duration)
    if psd_duration < 0.5:
        raise ValueError(f"strain segment is too short to whiten: {duration:.3f} s.")
    if psd_duration not in (0.5, 1.0, 2.0) and psd_duration < segment_duration:
        psd_duration = max(value for value in (0.5, 1.0, 2.0) if value <= duration)

    psd = series.psd(psd_duration, **psd_kwargs)
    psd = pycbc_psd.interpolate(psd, series.delta_f)
    filter_duration = min(float(max_filter_duration), psd_duration)
    filter_length = int(filter_duration * float(series.sample_rate))
    psd = pycbc_psd.inverse_spectrum_truncation(
        psd,
        max_filter_len=filter_length,
        low_frequency_cutoff=low_frequency_cutoff,
        trunc_method="hann",
    )
    whitened = (series.to_frequencyseries() * (1.0 / psd) ** 0.5).to_timeseries()
    if bandpass_lower is not None and bandpass_lower > 0:
        whitened = highpass_fir(
            whitened,
            frequency=bandpass_lower,
            order=max(128, int(2 * whitened.sample_rate / bandpass_lower)),
        )
    if bandpass_upper is not None and bandpass_upper < whitened.sample_rate / 2:
        whitened = lowpass_fir(
            whitened,
            frequency=bandpass_upper,
            order=max(128, int(2 * whitened.sample_rate / bandpass_upper)),
        )
    return np.asarray(whitened.numpy(), dtype=np.float32)


def prewhiten_file(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    detectors: Sequence[str],
    low_frequency_cutoff: float,
    segment_duration: float,
    max_filter_duration: float,
    bandpass_lower: float | None,
    bandpass_upper: float | None,
    force: bool,
    input_content_hash: bool,
) -> None:
    """Whiten all detector segments while retaining timing metadata."""
    source_path = os.path.realpath(os.path.expanduser(input_path))
    destination_path = os.path.realpath(os.path.expanduser(output_path))
    if source_path == destination_path:
        raise ValueError("whitening input and output paths must be distinct.")

    source = file_identity(input_path, content_hash=input_content_hash)
    settings = {
        "detectors": list(detectors),
        "low_frequency_cutoff": low_frequency_cutoff,
        "segment_duration": segment_duration,
        "max_filter_duration": max_filter_duration,
        "bandpass_lower": bandpass_lower,
        "bandpass_upper": bandpass_upper,
    }
    if os.path.exists(output_path):
        if not force:
            with h5py.File(output_path, "r") as stream:
                if (
                    stream.attrs.get("source_identity_json") != canonical_json(source)
                    or stream.attrs.get("preprocessing_json") != canonical_json(settings)
                ):
                    raise RuntimeError(
                        "existing whitened file has different source or settings; "
                        "rerun with --force."
                    )
            return
        os.unlink(output_path)

    with h5py.File(input_path, "r") as source_stream, h5py.File(
        output_path, "w"
    ) as destination:
        destination.attrs["source_identity_json"] = canonical_json(source)
        destination.attrs["preprocessing_json"] = canonical_json(settings)
        groups = {name: destination.create_group(name) for name in detectors}
        for key in source_stream[detectors[0]]:
            for detector in detectors:
                original = source_stream[detector][key]
                values = whiten(
                    original[()],
                    delta_t=float(original.attrs["delta_t"]),
                    segment_duration=segment_duration,
                    max_filter_duration=max_filter_duration,
                    low_frequency_cutoff=low_frequency_cutoff,
                    bandpass_lower=bandpass_lower,
                    bandpass_upper=bandpass_upper,
                )
                dataset = groups[detector].create_dataset(
                    key, data=values, compression="gzip"
                )
                dataset.attrs["delta_t"] = original.attrs["delta_t"]
                dataset.attrs["start_time"] = original.attrs["start_time"]


__all__ = ["prewhiten_file", "whiten"]
