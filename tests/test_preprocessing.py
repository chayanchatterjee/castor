import numpy as np
import pytest

from castor_gw.preprocessing import whiten


def test_pycbc_whitening_returns_finite_float32_strain():
    pytest.importorskip("pycbc")
    sample_rate = 512
    duration = 8
    generator = np.random.default_rng(2026)
    strain = generator.normal(size=sample_rate * duration)

    whitened = whiten(
        strain,
        delta_t=1 / sample_rate,
        segment_duration=2.0,
        max_filter_duration=2.0,
        low_frequency_cutoff=15.0,
        bandpass_lower=20.0,
    )

    assert whitened.shape == strain.shape
    assert whitened.dtype == np.dtype("float32")
    assert np.isfinite(whitened).all()
    assert np.std(whitened) > 0
