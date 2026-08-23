import numpy as np
import pytest
import torch

from castor_gw.models.statistics import (
    combined_statistic_numpy,
    combined_statistic_torch,
    frame_coherence_numpy,
    signal_log_odds_from_logits_numpy,
    signal_log_odds_from_logits_torch,
)


def test_binary_signal_log_odds_is_logit_difference():
    logits = torch.tensor(
        [[2.0, 5.0], [-3.0, 7.0]],
        dtype=torch.float64,
    )

    result = signal_log_odds_from_logits_torch(logits)

    torch.testing.assert_close(result, logits[:, 1] - logits[:, 0])


def test_signal_log_odds_remains_finite_for_extreme_logits():
    logits = torch.tensor(
        [[1000.0, -1000.0], [-1000.0, 1000.0]],
    )

    result = signal_log_odds_from_logits_torch(logits)

    assert torch.isfinite(result).all()
    torch.testing.assert_close(
        result,
        torch.tensor([-2000.0, 2000.0]),
    )


def test_combined_statistic_matches_logsumexp_definition():
    s_h = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    s_l = torch.tensor([1.0, 0.0, 4.0], dtype=torch.float64)

    result = combined_statistic_torch(s_h, s_l)
    expected = torch.logsumexp(
        torch.stack((s_h, s_l, s_h + s_l)),
        dim=0,
    )

    torch.testing.assert_close(result, expected)
    assert result[1].item() == pytest.approx(np.log(3.0))


def test_numpy_and_torch_statistics_agree():
    logits = np.array(
        [[-4.0, 2.0], [0.5, -1.5], [30.0, 31.0]],
        dtype=np.float32,
    )

    np_odds = signal_log_odds_from_logits_numpy(logits)
    torch_odds = signal_log_odds_from_logits_torch(
        torch.from_numpy(logits)
    ).numpy()

    np.testing.assert_allclose(np_odds, torch_odds, rtol=1e-6)

    np_combined = combined_statistic_numpy(np_odds, np_odds[::-1])
    torch_combined = combined_statistic_torch(
        torch.from_numpy(np_odds),
        torch.from_numpy(np_odds[::-1].copy()),
    ).numpy()

    np.testing.assert_allclose(np_combined, torch_combined, rtol=1e-6)


def test_flat_frame_profiles_have_zero_coherence():
    flat = np.full((2, 8), 0.5, dtype=np.float32)

    result = frame_coherence_numpy(flat, flat)

    np.testing.assert_array_equal(
        result,
        np.zeros(2, dtype=np.float32),
    )


def test_identical_frame_profiles_have_near_unit_coherence():
    profile = np.array(
        [[0.0, 1.0, 3.0, 1.0, 0.0]],
        dtype=np.float32,
    )

    result = frame_coherence_numpy(profile, profile, max_shift=0)

    assert result[0] == pytest.approx(1.0, abs=1e-6)


def test_weak_profile_does_not_receive_high_coherence():
    strong = np.array(
        [[0.0, 0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    weak = 0.01 * strong

    result = frame_coherence_numpy(strong, weak, max_shift=0)

    assert 0.009 < result[0] < 0.011


def test_numpy_outputs_are_float32_and_preserve_batch_shape():
    logits = np.zeros((3, 2), dtype=np.float64)

    odds = signal_log_odds_from_logits_numpy(logits)
    combined = combined_statistic_numpy(odds, odds)

    assert odds.shape == (3,)
    assert combined.shape == (3,)
    assert odds.dtype == np.float32
    assert combined.dtype == np.float32
