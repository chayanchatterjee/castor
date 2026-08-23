import pytest
import torch
from torch.nn import functional as F

from castor_gw.training.losses import (
    CastorLoss,
    FrameLoss,
    RegularizedBCELoss,
    SignalVsNoiseLoss,
    build_frame_target,
    estimate_merger_tokens,
)


def test_regularized_bce_matches_paper_formula():
    probabilities = torch.tensor(
        [[0.8, 0.2], [0.25, 0.75]], dtype=torch.float64
    )
    targets = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64
    )
    epsilon = 1e-6

    result = RegularizedBCELoss(epsilon=epsilon)(probabilities, targets)
    transformed = epsilon + (1.0 - 2.0 * epsilon) * probabilities
    expected = F.binary_cross_entropy(transformed, targets)

    torch.testing.assert_close(result, expected)


def test_signal_vs_noise_loss_uses_signal_index_zero():
    predictions = {
        "class_logits": torch.tensor(
            [[[3.0, -1.0], [-2.0, 4.0]]], dtype=torch.float64
        )
    }
    class_indices = torch.tensor([[0, 1]])

    loss, metrics = SignalVsNoiseLoss()(predictions, class_indices)

    probabilities = torch.softmax(predictions["class_logits"], dim=-1)
    targets = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
    transformed = 1e-6 + (1.0 - 2e-6) * probabilities
    expected = F.binary_cross_entropy(transformed, targets)
    torch.testing.assert_close(loss, expected)
    assert metrics == {"total": pytest.approx(loss.item()), "cls": pytest.approx(loss.item())}


def test_estimate_merger_tokens_matches_paper_mapping():
    clean = torch.zeros(2, 2, 32)
    clean[0, 0, 7] = 3.0
    clean[0, 1, 24] = 2.0
    clean[1, 0, 31] = 1.0

    result = estimate_merger_tokens(clean, n_tokens=8, smooth_kernel=1)

    expected = torch.tensor([[1, 6], [7, -1]])
    torch.testing.assert_close(result, expected)


def test_merger_token_smoothing_matches_original_formula():
    torch.manual_seed(2026)
    clean = torch.randn(3, 2, 33)

    result = estimate_merger_tokens(clean, n_tokens=7, smooth_kernel=5)

    power = clean.reshape(6, 1, 33).square()
    power = F.avg_pool1d(power, kernel_size=5, stride=1, padding=2)
    peak = power.squeeze(1).argmax(dim=-1).float()
    expected = torch.floor(peak * 7 / power.shape[-1]).long()
    expected = expected.clamp(0, 6).reshape(3, 2)
    torch.testing.assert_close(result, expected)


def test_frame_target_matches_truncated_gaussian():
    merger_tokens = torch.tensor([[0, 3], [-1, 5]])

    result = build_frame_target(merger_tokens, n_tokens=6, sigma_tokens=1.5)

    positions = torch.arange(6).view(1, 1, 6).float()
    peaks = merger_tokens.float().unsqueeze(-1)
    expected = torch.exp(-((positions - peaks) ** 2) / (2.0 * 1.5**2))
    expected *= (merger_tokens >= 0).float().unsqueeze(-1)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(result[1, 0], torch.zeros(6))


def test_frame_loss_matches_weighted_paper_formula():
    logits = torch.tensor(
        [[[0.0, 1.0, -1.0, 0.5], [2.0, 0.0, -2.0, 1.0]]],
        dtype=torch.float64,
    )
    predictions = {"frame_logits": logits}
    merger_tokens = torch.tensor([[1, -1]])
    criterion = FrameLoss(n_tokens=4, sigma_tokens=1.5, weight=0.3)

    result = criterion(predictions, merger_tokens)

    target = build_frame_target(merger_tokens, 4, 1.5)
    expected = 0.3 * F.binary_cross_entropy_with_logits(logits, target)
    torch.testing.assert_close(result, expected)


def test_joint_loss_is_exact_sum_of_components():
    predictions = {
        "class_logits": torch.tensor([[[2.0, -1.0], [1.5, -0.5]]]),
        "frame_logits": torch.zeros(1, 2, 4),
    }
    classes = torch.zeros(1, 2, dtype=torch.long)
    merger_tokens = torch.tensor([[1, 2]])
    criterion = CastorLoss(n_tokens=4, frame_weight=0.3)

    loss, metrics = criterion(predictions, classes, merger_tokens)
    class_loss, _ = criterion.classification(predictions, classes)
    frame_loss = criterion.frame(predictions, merger_tokens)

    torch.testing.assert_close(loss, class_loss + frame_loss)
    assert metrics["cls"] == pytest.approx(class_loss.item())
    assert metrics["frame"] == pytest.approx(frame_loss.item())
    assert metrics["total"] == pytest.approx(loss.item())


@pytest.mark.parametrize(
    ("criterion", "predictions", "classes", "message"),
    [
        (
            SignalVsNoiseLoss(),
            {"class_logits": torch.zeros(2, 2)},
            torch.zeros(2, 2, dtype=torch.long),
            "shape",
        ),
        (
            SignalVsNoiseLoss(),
            {"class_logits": torch.zeros(1, 2, 2)},
            torch.zeros(1, 1, dtype=torch.long),
            "class_idx",
        ),
        (
            SignalVsNoiseLoss(),
            {"class_logits": torch.zeros(1, 2, 2)},
            torch.tensor([[0, 2]]),
            "0 or 1",
        ),
    ],
)
def test_classification_loss_rejects_invalid_contract(
    criterion, predictions, classes, message
):
    with pytest.raises(ValueError, match=message):
        criterion(predictions, classes)


@pytest.mark.parametrize("epsilon", [-1e-6, 0.5, float("nan")])
def test_regularized_bce_rejects_invalid_epsilon(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        RegularizedBCELoss(epsilon=epsilon)


@pytest.mark.parametrize("smooth_kernel", [0, 2])
def test_merger_estimator_requires_positive_odd_smoothing(smooth_kernel):
    with pytest.raises(ValueError, match="smooth_kernel"):
        estimate_merger_tokens(
            torch.zeros(1, 2, 32),
            n_tokens=8,
            smooth_kernel=smooth_kernel,
        )


@pytest.mark.parametrize("sigma_tokens", [0.0, -1.0, float("inf")])
def test_frame_target_rejects_invalid_sigma(sigma_tokens):
    with pytest.raises(ValueError, match="sigma_tokens"):
        build_frame_target(
            torch.zeros(1, 2, dtype=torch.long),
            n_tokens=4,
            sigma_tokens=sigma_tokens,
        )


def test_frame_target_rejects_out_of_range_tokens():
    with pytest.raises(ValueError, match="merger_token"):
        build_frame_target(torch.tensor([[4, -1]]), n_tokens=4)


def test_frame_loss_rejects_wrong_token_dimension():
    criterion = FrameLoss(n_tokens=4)
    predictions = {"frame_logits": torch.zeros(1, 2, 5)}

    with pytest.raises(ValueError, match="frame_logits"):
        criterion(predictions, torch.zeros(1, 2, dtype=torch.long))
