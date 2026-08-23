import pytest
import torch
from torch import nn

from castor_gw.training.ema import ExponentialMovingAverage


class BufferedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2.0]))
        self.frozen = nn.Parameter(
            torch.tensor([10.0]),
            requires_grad=False,
        )
        self.register_buffer(
            "running_value",
            torch.tensor([7.0]),
        )


@pytest.mark.parametrize("decay", [-0.1, 1.0, 1.5])
def test_invalid_decay_is_rejected(decay):
    model = BufferedModel()

    with pytest.raises(ValueError, match="decay"):
        ExponentialMovingAverage(model, decay=decay)


def test_shadow_contains_only_trainable_parameters():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    assert set(ema.shadow) == {"weight"}


def test_shadow_state_is_cloned_from_model():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    with torch.no_grad():
        model.weight.fill_(99.0)

    torch.testing.assert_close(
        ema.shadow["weight"],
        torch.tensor([2.0]),
    )


def test_update_applies_exponential_moving_average():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.75)

    with torch.no_grad():
        model.weight.fill_(6.0)

    ema.update(model)

    # 0.75 * 2 + 0.25 * 6 = 3
    torch.testing.assert_close(
        ema.shadow["weight"],
        torch.tensor([3.0]),
    )


def test_copy_to_replaces_trainable_parameters_only():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    ema.shadow["weight"] = torch.tensor([4.0])

    with torch.no_grad():
        model.weight.fill_(100.0)
        model.frozen.fill_(20.0)

    ema.copy_to(model)

    torch.testing.assert_close(
        model.weight,
        torch.tensor([4.0]),
    )
    torch.testing.assert_close(
        model.frozen,
        torch.tensor([20.0]),
    )


def test_complete_model_state_preserves_buffers():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    ema.shadow["weight"] = torch.tensor([4.0])

    state = ema.model_state_dict(model)

    torch.testing.assert_close(
        state["weight"],
        torch.tensor([4.0]),
    )
    torch.testing.assert_close(
        state["frozen"],
        torch.tensor([10.0]),
    )
    torch.testing.assert_close(
        state["running_value"],
        torch.tensor([7.0]),
    )


def test_complete_model_state_is_independent_copy():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    state = ema.model_state_dict(model)

    state["weight"].fill_(100.0)
    state["running_value"].fill_(100.0)

    torch.testing.assert_close(
        ema.shadow["weight"],
        torch.tensor([2.0]),
    )
    torch.testing.assert_close(
        model.running_value,
        torch.tensor([7.0]),
    )


def test_ema_can_restore_from_complete_model_state():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    complete_state = {
        "weight": torch.tensor([8.0]),
        "frozen": torch.tensor([10.0]),
        "running_value": torch.tensor([7.0]),
    }

    ema.load_model_state_dict(model, complete_state)

    torch.testing.assert_close(
        ema.shadow["weight"],
        torch.tensor([8.0]),
    )


def test_ema_restore_rejects_missing_trainable_parameter():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    incomplete_state = {
        "frozen": torch.tensor([10.0]),
        "running_value": torch.tensor([7.0]),
    }

    with pytest.raises(KeyError, match="weight"):
        ema.load_model_state_dict(model, incomplete_state)


def test_ema_restore_rejects_wrong_parameter_shape():
    model = BufferedModel()
    ema = ExponentialMovingAverage(model, decay=0.9)

    invalid_state = {
        "weight": torch.tensor([1.0, 2.0]),
        "frozen": torch.tensor([10.0]),
        "running_value": torch.tensor([7.0]),
    }

    with pytest.raises(ValueError, match="shape"):
        ema.load_model_state_dict(model, invalid_state)
