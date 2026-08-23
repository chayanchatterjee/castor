from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from castor_gw.data import (
    PREGENERATED_SCALE,
    PregeneratedPairDataset,
    center_crop_or_pad_array,
    center_crop_or_pad_tensor,
    prepare_pregenerated_batch,
)


def _write_group(
    path: Path,
    waveforms: np.ndarray,
    noises: np.ndarray,
    group_name: str = "training",
) -> None:
    with h5py.File(path, "w") as output:
        group = output.create_group(group_name)
        group.create_dataset("waveforms", data=waveforms)
        group.create_dataset("noises", data=noises)


@pytest.fixture
def dataset_directory(tmp_path):
    waveforms_a = np.zeros((2, 2, 8), dtype=np.float32)
    waveforms_a[0, :, 3] = 1.0
    waveforms_a[1, :, 5] = 2.0
    noises_a = np.stack(
        [np.full((2, 8), value, dtype=np.float32) for value in range(4)]
    )
    _write_group(tmp_path / "a.h5", waveforms_a, noises_a)

    waveforms_b = np.zeros((1, 2, 8), dtype=np.float32)
    waveforms_b[0, :, 4] = 3.0
    noises_b = np.stack(
        [np.full((2, 8), value, dtype=np.float32) for value in (4, 5)]
    )
    _write_group(tmp_path / "b.hdf5", waveforms_b, noises_b)
    (tmp_path / "ignored.txt").write_text("not HDF5")
    return tmp_path


def test_dataset_preserves_sorted_file_and_historical_index_order(
    dataset_directory,
):
    dataset = PregeneratedPairDataset(
        dataset_directory,
        group_name="training",
        kernel_size=8,
        deterministic_snr=True,
    )

    assert dataset.source_files == (
        dataset_directory / "a.h5",
        dataset_directory / "b.hdf5",
    )
    assert dataset.n_waveforms == 3
    assert dataset.n_noises == 6
    assert len(dataset) == 6
    torch.testing.assert_close(dataset.noises[:, 0, 0], torch.arange(6).float())


def test_signal_sample_matches_paper_injection_and_scale(dataset_directory):
    dataset = PregeneratedPairDataset(
        dataset_directory,
        group_name="training",
        kernel_size=8,
        snr_range=(7.0, 20.0),
        scale=PREGENERATED_SCALE,
        random_seed=2026,
        deterministic_snr=True,
    )

    strain, class_idx, clean = dataset[1]

    rng = np.random.default_rng(np.random.SeedSequence([2026, 1]))
    snr = float(rng.uniform(7.0, 20.0))
    expected_clean = snr * dataset.waveforms[1] / PREGENERATED_SCALE
    expected_strain = (
        dataset.noises[1] + snr * dataset.waveforms[1]
    ) / PREGENERATED_SCALE
    torch.testing.assert_close(clean, expected_clean)
    torch.testing.assert_close(strain, expected_strain)
    torch.testing.assert_close(class_idx, torch.zeros(2, dtype=torch.long))


def test_noise_sample_has_noise_class_and_zero_clean_signal(dataset_directory):
    dataset = PregeneratedPairDataset(
        dataset_directory,
        group_name="training",
        kernel_size=8,
        deterministic_snr=True,
    )

    strain, class_idx, clean = dataset[4]

    torch.testing.assert_close(strain, dataset.noises[4] / 32.0)
    torch.testing.assert_close(class_idx, torch.ones(2, dtype=torch.long))
    torch.testing.assert_close(clean, torch.zeros_like(strain))


def test_deterministic_snr_is_stable_per_index(dataset_directory):
    first = PregeneratedPairDataset(
        dataset_directory,
        "training",
        kernel_size=8,
        random_seed=17,
        deterministic_snr=True,
    )
    second = PregeneratedPairDataset(
        dataset_directory,
        "training",
        kernel_size=8,
        random_seed=17,
        deterministic_snr=True,
    )

    torch.testing.assert_close(first[0][0], first[0][0])
    torch.testing.assert_close(first[0][0], second[0][0])


def test_seeded_fraction_selects_stable_independent_subsets(tmp_path):
    waveforms = np.arange(10 * 2 * 4, dtype=np.float32).reshape(10, 2, 4)
    noises = np.arange(20 * 2 * 4, dtype=np.float32).reshape(20, 2, 4)
    _write_group(tmp_path / "samples.h5", waveforms, noises, "validation")

    first = PregeneratedPairDataset(
        tmp_path,
        "validation",
        kernel_size=4,
        fraction=0.2,
        random_seed=41,
        deterministic_snr=True,
    )
    second = PregeneratedPairDataset(
        tmp_path,
        "validation",
        kernel_size=4,
        fraction=0.2,
        random_seed=41,
        deterministic_snr=True,
    )

    assert first.n_waveforms == 2
    assert first.n_noises == 4
    torch.testing.assert_close(first.waveforms, second.waveforms)
    torch.testing.assert_close(first.noises, second.noises)


def test_center_crop_and_pad_match_paper_convention():
    array = np.arange(7, dtype=np.float32).reshape(1, 1, 7)
    tensor = torch.from_numpy(array.copy())

    np.testing.assert_array_equal(
        center_crop_or_pad_array(array, 4),
        array[..., 1:5],
    )
    torch.testing.assert_close(
        center_crop_or_pad_tensor(tensor, 4),
        tensor[..., 1:5],
    )

    expected_array = np.zeros((1, 1, 10), dtype=np.float32)
    expected_array[..., 1:8] = array
    np.testing.assert_array_equal(
        center_crop_or_pad_array(array, 10),
        expected_array,
    )
    torch.testing.assert_close(
        center_crop_or_pad_tensor(tensor, 10),
        torch.from_numpy(expected_array),
    )


def test_prepare_batch_moves_types_and_computes_masked_merger_tokens():
    strain = torch.zeros(2, 2, 8, dtype=torch.float64)
    classes = torch.tensor([[0, 0], [1, 1]], dtype=torch.int32)
    clean = torch.zeros(2, 2, 8, dtype=torch.float64)
    clean[0, :, 5] = 2.0
    clean[1, :, 3] = 99.0

    result = prepare_pregenerated_batch(
        (strain, classes, clean),
        device="cpu",
        kernel_size=6,
        n_tokens=3,
        smooth_kernel=1,
    )

    assert result.source == "pregen"
    assert result.strain.dtype == torch.float32
    assert result.class_idx.dtype == torch.long
    assert result.strain.shape == (2, 2, 6)
    torch.testing.assert_close(
        result.merger_token,
        torch.tensor([[2, 2], [-1, -1]]),
    )


@pytest.mark.parametrize(
    ("keyword", "value", "message"),
    [
        ("fraction", 0.0, "fraction"),
        ("fraction", 1.1, "fraction"),
        ("scale", 0.0, "scale"),
        ("snr_range", (20.0, 7.0), "snr_range"),
        ("kernel_size", 0, "kernel_size"),
        ("sample_rate", 0, "sample_rate"),
    ],
)
def test_dataset_rejects_invalid_configuration(
    dataset_directory, keyword, value, message
):
    kwargs = {
        "group_name": "training",
        "kernel_size": 8,
        keyword: value,
    }
    with pytest.raises(ValueError, match=message):
        PregeneratedPairDataset(dataset_directory, **kwargs)


def test_dataset_rejects_missing_hdf_files(tmp_path):
    with pytest.raises(RuntimeError, match="No HDF5 files"):
        PregeneratedPairDataset(tmp_path, "training", kernel_size=8)


@pytest.mark.parametrize("missing_name", ["waveforms", "noises"])
def test_dataset_rejects_missing_group_dataset(tmp_path, missing_name):
    with h5py.File(tmp_path / "broken.h5", "w") as output:
        group = output.create_group("training")
        present_name = "noises" if missing_name == "waveforms" else "waveforms"
        group.create_dataset(
            present_name,
            data=np.zeros((2, 2, 8), dtype=np.float32),
        )

    with pytest.raises(OSError, match=missing_name):
        PregeneratedPairDataset(tmp_path, "training", kernel_size=8)


def test_dataset_rejects_wrong_detector_count(tmp_path):
    samples = np.zeros((2, 3, 8), dtype=np.float32)
    _write_group(tmp_path / "broken.h5", samples, samples)

    with pytest.raises(ValueError, match="detectors"):
        PregeneratedPairDataset(tmp_path, "training", kernel_size=8)


def test_dataset_rejects_incompatible_waveform_and_noise_shapes(tmp_path):
    waveforms = np.zeros((2, 2, 8), dtype=np.float32)
    noises = np.zeros((4, 2, 9), dtype=np.float32)
    _write_group(tmp_path / "broken.h5", waveforms, noises)

    with pytest.raises(ValueError, match="sample lengths"):
        PregeneratedPairDataset(tmp_path, "training", kernel_size=8)
