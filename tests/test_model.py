import pytest
import torch
from torch import nn

from castor_gw.models.castor import (
    CLASS_INDEX,
    CLASS_NAMES,
    AttnPool,
    TDEncoder,
    TDSiameseModel,
)


@pytest.fixture
def model():
    torch.manual_seed(2026)
    return TDSiameseModel(input_instance_norm=False).eval()


def test_default_architecture_contract(model):
    assert CLASS_NAMES == ("signal", "gauss_noise")
    assert CLASS_INDEX == {"signal": 0, "gauss_noise": 1}
    assert model.n_detectors == 2
    assert model.sample_rate == 2048
    assert model.kernel_size == 2048
    assert model.n_tokens == 64
    assert model.num_classes == 2

    assert sum(parameter.numel() for parameter in model.parameters()) == 2_938_755
    assert len(model.state_dict()) == 92

    assert isinstance(model.encoder, TDEncoder)
    assert isinstance(model.pool, AttnPool)
    assert isinstance(model.encoder.input_norm, nn.Identity)


def test_instance_normalization_can_be_enabled():
    model = TDSiameseModel(input_instance_norm=True)

    assert isinstance(model.encoder.input_norm, nn.InstanceNorm1d)
    assert model.encoder.input_norm.affine is False


def test_forward_output_shapes(model):
    inputs = torch.zeros(1, 2, 2048)

    with torch.no_grad():
        outputs = model(inputs)

    assert set(outputs) == {"class_logits", "frame_logits"}
    assert outputs["class_logits"].shape == (1, 2, 2)
    assert outputs["frame_logits"].shape == (1, 2, 64)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1, 2048),
        (1, 3, 2048),
        (1, 2, 1024),
    ],
)
def test_forward_rejects_incompatible_input_shapes(model, shape):
    inputs = torch.zeros(shape)

    with pytest.raises(ValueError):
        model(inputs)


def test_model_rejects_non_paper_class_count():
    with pytest.raises(ValueError, match="exactly two classes"):
        TDSiameseModel(num_classes=6)


def test_state_dictionary_round_trip(model):
    torch.manual_seed(17)
    restored = TDSiameseModel(input_instance_norm=False)

    restored.load_state_dict(model.state_dict(), strict=True)

    expected = model.state_dict()
    actual = restored.state_dict()

    assert expected.keys() == actual.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name])
