import importlib.util

import h5py
import numpy as np
import pytest
import torch

from castor_gw.data.ml4gw import (
    ML4GWConfig,
    ML4GWDependencyError,
    ML4GWOnlineBatchProvider,
    component_masses_to_chirp_mass_ratio,
    ml4gw_loader_seed,
    require_ml4gw,
)
from castor_gw.models import TDSiameseModel
from castor_gw.reproducibility import seed_everything
from castor_gw.training import CastorLoss
from castor_gw.training.losses import estimate_merger_tokens


def test_paper_online_configuration_defaults():
    config = ML4GWConfig()

    assert config.ifos == ("H1", "L1")
    assert config.sample_rate == 2048
    assert config.kernel_length == 1.0
    assert config.fduration == 2.0
    assert config.psd_length == 16.0
    assert config.fftlength == 2.0
    assert config.highpass == 20.0
    assert config.waveform_probability == 0.5
    assert config.mass_range == (10.0, 50.0)
    assert config.snr_range == (7.0, 20.0)
    assert config.batch_size == 128
    assert config.steps_per_epoch == 50
    assert config.kernel_size == 2048
    assert config.window_size == 6144
    assert config.psd_size == 32768


def test_online_loader_seed_matches_validated_source():
    assert ml4gw_loader_seed(2026, epoch=0) == 2127
    assert ml4gw_loader_seed(2026, epoch=3) == 5154


def test_component_mass_conversion_matches_paper_formula():
    mass_a = torch.tensor([10.0, 45.0], dtype=torch.float64)
    mass_b = torch.tensor([50.0, 20.0], dtype=torch.float64)

    chirp_mass, mass_ratio, mass_1, mass_2 = (
        component_masses_to_chirp_mass_ratio(mass_a, mass_b)
    )

    expected_mass_1 = torch.maximum(mass_a, mass_b)
    expected_mass_2 = torch.minimum(mass_a, mass_b)
    expected_chirp = (
        (expected_mass_1 * expected_mass_2) ** 0.6
        / (expected_mass_1 + expected_mass_2) ** 0.2
    )
    torch.testing.assert_close(mass_1, expected_mass_1)
    torch.testing.assert_close(mass_2, expected_mass_2)
    torch.testing.assert_close(chirp_mass, expected_chirp)
    torch.testing.assert_close(mass_ratio, expected_mass_2 / expected_mass_1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"waveform_probability": -0.1},
        {"waveform_probability": 1.1},
        {"mass_range": (50.0, 10.0)},
        {"snr_range": (20.0, 7.0)},
        {"sample_rate": 0},
        {"batch_size": 0},
        {"steps_per_epoch": 0},
    ],
)
def test_online_configuration_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        ML4GWConfig(**kwargs)


def test_online_config_records_complete_preprocessing():
    config = ML4GWConfig(seed=17)

    provenance = config.to_dict()

    assert provenance["seed"] == 17
    assert provenance["ifos"] == ["H1", "L1"]
    assert provenance["kernel_size"] == 2048
    assert provenance["window_size"] == 6144
    assert provenance["psd_size"] == 32768
    assert provenance["loader_seed_offset"] == 101
    assert provenance["epoch_seed_stride"] == 1009


@pytest.mark.skipif(
    importlib.util.find_spec("ml4gw") is not None,
    reason="This check applies only when the training extra is absent.",
)
def test_missing_dependency_error_names_training_extra(tmp_path):
    with pytest.raises(ML4GWDependencyError, match=r"castor-gw\[training\]"):
        require_ml4gw()

    with pytest.raises(ML4GWDependencyError, match=r"castor-gw\[training\]"):
        ML4GWOnlineBatchProvider(
            tmp_path,
            n_tokens=64,
            config=ML4GWConfig(),
            device="cpu",
        )


def test_online_augmentation_orchestration_matches_validated_source():
    config = ML4GWConfig(
        sample_rate=8,
        kernel_length=1.0,
        fduration=2.0,
        psd_length=2.0,
        fftlength=1.0,
        highpass=1.0,
        chunk_length=4.0,
        waveform_duration=2.0,
        f_min=1.0,
        f_ref=1.0,
        batch_size=2,
        steps_per_epoch=1,
        num_workers=0,
        pin_memory=False,
    )
    provider = object.__new__(ML4GWOnlineBatchProvider)
    provider.config = config
    provider.device = torch.device("cpu")
    provider.n_tokens = 4
    provider.spectral_density = lambda background: torch.ones(
        background.shape[0], background.shape[1], 3, dtype=torch.float64
    )
    provider.whitener = lambda values, psd: values

    mask = torch.tensor([True, False])
    responses = torch.zeros(1, 2, config.window_size)
    responses[0, 0, 12] = 3.0
    responses[0, 1, 15] = 2.0
    provider.generate_waveforms = lambda batch_size: (
        torch.zeros(1, 16),
        torch.zeros(1, 16),
        mask,
        torch.tensor([10.0]),
    )
    provider.project_waveforms = lambda cross, plus: responses
    provider.rescale_snrs = lambda values, psd, snrs: values
    provider.sample_waveforms = lambda values: values

    batch = torch.zeros(2, 2, config.psd_size + config.window_size)
    batch[:, :, config.psd_size :] = 1.0

    result = provider.augment(batch)

    expected_strain = torch.ones(2, 2, config.window_size)
    expected_strain[0] += responses[0]
    expected_clean = torch.zeros_like(expected_strain)
    expected_clean[0] = responses[0]
    expected_classes = torch.tensor([[0, 0], [1, 1]])
    expected_tokens = estimate_merger_tokens(expected_clean, n_tokens=4)
    expected_tokens[1] = -1
    torch.testing.assert_close(result.strain, expected_strain)
    torch.testing.assert_close(result.class_idx, expected_classes)
    torch.testing.assert_close(result.merger_token, expected_tokens)
    assert result.source == "ml4gw"


@pytest.mark.skipif(
    importlib.util.find_spec("ml4gw") is None,
    reason="Install castor-gw[training] to run the real ML4GW smoke test.",
)
def test_real_ml4gw_cpu_pipeline(tmp_path):
    seed_everything(2026, deterministic=True)
    config = ML4GWConfig(
        batch_size=2,
        steps_per_epoch=1,
        reads_per_chunk=2,
        waveform_probability=1.0,
        mass_range=(10.0, 50.0),
        snr_range=(7.0, 20.0),
        seed=2026,
        num_workers=0,
        pin_memory=False,
    )
    sample_count = int(config.chunk_length * config.sample_rate) + 1
    rng = np.random.default_rng(2026)
    with h5py.File(tmp_path / "background.h5", "w") as output:
        for ifo in config.ifos:
            output.create_dataset(
                ifo,
                data=rng.normal(size=sample_count).astype(np.float32),
                chunks=(min(sample_count, 16384),),
            )

    provider = ML4GWOnlineBatchProvider(
        tmp_path,
        n_tokens=64,
        config=config,
        device="cpu",
    )
    provider.start_epoch(0)
    batch = provider()

    assert batch.source == "ml4gw"
    assert batch.strain.shape == (2, 2, 2048)
    assert batch.class_idx.shape == (2, 2)
    assert batch.merger_token.shape == (2, 2)
    assert batch.strain.dtype == torch.float32
    assert batch.class_idx.dtype == torch.long
    assert torch.isfinite(batch.strain).all()
    assert torch.equal(batch.class_idx, torch.zeros_like(batch.class_idx))
    assert bool(((batch.merger_token >= 0) & (batch.merger_token < 64)).all())

    model = TDSiameseModel(input_instance_norm=True).eval()
    criterion = CastorLoss(n_tokens=model.n_tokens)
    with torch.no_grad():
        predictions = model(batch.strain)
        loss, metrics = criterion(
            predictions,
            batch.class_idx,
            batch.merger_token,
        )

    assert predictions["class_logits"].shape == (2, 2, 2)
    assert predictions["frame_logits"].shape == (2, 2, 64)
    assert torch.isfinite(loss)
    assert all(np.isfinite(value) for value in metrics.values())
