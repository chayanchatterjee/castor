from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from castor_gw.data import PregeneratedLoaderFactory
from castor_gw.data.loaders import pregenerated_loader_seed
from castor_gw.reproducibility import seed_everything
from castor_gw.training import (
    CastorTrainer,
    LinearPregeneratedCurriculum,
    TrainerConfig,
    TrainingBatch,
)


class TinyCastor(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.25))
        self.n_detectors = 2
        self.kernel_size = 8
        self.n_tokens = 4
        self.d_model = 1
        self.n_layers = 1
        self.n_heads = 1
        self.num_classes = 2
        self.input_instance_norm = False

    def forward(self, strain):
        summary = strain.mean(dim=-1) * self.weight
        class_logits = torch.stack((summary, -summary), dim=-1)
        frame_logits = self.weight * strain[..., ::2]
        return {
            "class_logits": class_logits,
            "frame_logits": frame_logits,
        }


def _write_training_file(path: Path) -> None:
    waveforms = np.zeros((4, 2, 8), dtype=np.float32)
    for index in range(4):
        waveforms[index, :, index + 2] = index + 1
    noises = np.stack(
        [np.full((2, 8), index + 1, dtype=np.float32) for index in range(8)]
    )
    with h5py.File(path, "w") as output:
        for group_name in ("training", "validation"):
            group = output.create_group(group_name)
            group.create_dataset("waveforms", data=waveforms)
            group.create_dataset("noises", data=noises)


@pytest.fixture
def loader_factory(tmp_path):
    _write_training_file(tmp_path / "samples.h5")
    return PregeneratedLoaderFactory(
        tmp_path,
        kernel_size=8,
        sample_rate=2048,
        batch_size=2,
        snr_range=(7.0, 20.0),
        validation_fraction=0.5,
        seed=2026,
        pin_memory=False,
    )


def test_curriculum_matches_paper_linear_schedule():
    curriculum = LinearPregeneratedCurriculum(
        start=0.1,
        end=0.3,
        ramp_epochs=100,
    )

    assert curriculum.probability(0) == pytest.approx(0.1)
    assert curriculum.probability(50) == pytest.approx(0.2)
    assert curriculum.probability(100) == pytest.approx(0.3)
    assert curriculum.probability(500) == pytest.approx(0.3)


def test_disabled_curriculum_never_selects_pregenerated():
    curriculum = LinearPregeneratedCurriculum(enabled=False)

    assert curriculum.probability(0) == 0.0
    assert curriculum.choose_pregenerated(100) is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start": -0.1},
        {"end": 1.1},
        {"ramp_epochs": -1},
    ],
)
def test_curriculum_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        LinearPregeneratedCurriculum(**kwargs)


def test_loader_seed_formula_matches_paper():
    assert pregenerated_loader_seed(2026, group_name="training", epoch=0) == 2228
    assert pregenerated_loader_seed(2026, group_name="training", epoch=3) == 5255
    assert pregenerated_loader_seed(2026, group_name="validation") == 2329


def test_training_loader_order_is_reproducible_per_epoch(loader_factory):
    first = loader_factory.training(epoch=4)
    second = loader_factory.training(epoch=4)
    other_epoch = loader_factory.training(epoch=5)

    first_order = list(first.sampler)
    second_order = list(second.sampler)
    other_order = list(other_epoch.sampler)

    assert first_order == second_order
    assert first_order != other_order
    assert first.drop_last is True


def test_validation_loader_is_fixed_and_deterministic(loader_factory):
    first = loader_factory.validation()
    second = loader_factory.validation()

    assert first.dataset is second.dataset
    assert list(first.sampler) == list(second.sampler)
    assert first.drop_last is False
    torch.testing.assert_close(first.dataset[0][0], second.dataset[0][0])


def _trainer(
    loader_factory,
    *,
    use_ema=True,
    checkpoint_directory=None,
):
    config = TrainerConfig(
        max_epochs=2,
        steps_per_epoch=1,
        learning_rate=1e-2,
        weight_decay=0.0,
        use_ema=use_ema,
        ema_decay=0.9,
        seed=2026,
    )
    curriculum = LinearPregeneratedCurriculum(
        start=1.0,
        end=1.0,
        ramp_epochs=0,
    )
    return CastorTrainer(
        TinyCastor(),
        config=config,
        curriculum=curriculum,
        pregenerated_loaders=loader_factory,
        dataset_manifest={"pregen": {"manifest_sha256": "test-data"}},
        checkpoint_directory=checkpoint_directory,
        device="cpu",
    )


def test_train_epoch_updates_all_training_state(loader_factory):
    seed_everything(2026)
    trainer = _trainer(loader_factory)
    initial_weight = trainer.model.weight.detach().clone()

    metrics = trainer.train_epoch()

    assert len(metrics) == 1
    assert metrics[0]["source"] == "pregen"
    assert metrics[0].keys() >= {"total", "cls", "frame"}
    assert trainer.current_epoch == 1
    assert trainer.global_step == 1
    assert trainer.scheduler.last_epoch == 1
    assert not torch.equal(trainer.model.weight, initial_weight)
    assert trainer.ema is not None


def test_validation_uses_ema_and_restores_raw_weights(loader_factory):
    trainer = _trainer(loader_factory)
    raw_weight = trainer.model.weight.detach().clone()
    trainer.ema.shadow["weight"] = torch.tensor(5.0)

    loss = trainer.validate()

    assert np.isfinite(loss)
    torch.testing.assert_close(trainer.model.weight, raw_weight)


def test_raw_training_does_not_create_ema(loader_factory):
    trainer = _trainer(loader_factory, use_ema=False)

    assert trainer.ema is None
    trainer.train_epoch()
    assert np.isfinite(trainer.validate())


@pytest.mark.parametrize("use_ema", [False, True])
def test_checkpoint_round_trip_restores_complete_state(
    loader_factory,
    tmp_path,
    use_ema,
):
    seed_everything(17)
    trainer = _trainer(loader_factory, use_ema=use_ema)
    trainer.train_epoch()
    path = tmp_path / "resume.pt"
    trainer.save_checkpoint(path)

    restored = _trainer(loader_factory, use_ema=use_ema)
    restored.load_checkpoint(path)

    assert restored.current_epoch == trainer.current_epoch
    assert restored.global_step == trainer.global_step
    assert restored.best_metric == trainer.best_metric
    assert restored.scheduler.state_dict() == trainer.scheduler.state_dict()
    torch.testing.assert_close(restored.model.weight, trainer.model.weight)
    if use_ema:
        torch.testing.assert_close(
            restored.ema.shadow["weight"],
            trainer.ema.shadow["weight"],
        )


def test_checkpoint_resume_matches_uninterrupted_training(
    loader_factory,
    tmp_path,
):
    seed_everything(31415)
    uninterrupted = _trainer(loader_factory)
    uninterrupted.train_epoch()
    checkpoint = tmp_path / "boundary.pt"
    uninterrupted.save_checkpoint(checkpoint)
    uninterrupted.train_epoch()

    resumed = _trainer(loader_factory)
    resumed.load_checkpoint(checkpoint)
    resumed.train_epoch()

    torch.testing.assert_close(resumed.model.weight, uninterrupted.model.weight)
    torch.testing.assert_close(
        resumed.ema.shadow["weight"],
        uninterrupted.ema.shadow["weight"],
    )
    assert resumed.optimizer.state_dict() == uninterrupted.optimizer.state_dict()
    assert resumed.scheduler.state_dict() == uninterrupted.scheduler.state_dict()
    assert resumed.current_epoch == uninterrupted.current_epoch == 2
    assert resumed.global_step == uninterrupted.global_step == 2


def test_fit_writes_best_and_last_resumable_checkpoints(
    loader_factory,
    tmp_path,
):
    trainer = _trainer(loader_factory, checkpoint_directory=tmp_path)

    history = trainer.fit(epochs_this_run=1)

    assert len(history) == 1
    assert history[0]["epoch"] == 1
    assert np.isfinite(history[0]["validation_loss"])
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "last.pt").is_file()


def test_trainer_requires_online_provider_when_curriculum_selects_it(
    loader_factory,
):
    trainer = CastorTrainer(
        TinyCastor(),
        config=TrainerConfig(max_epochs=1, steps_per_epoch=1, use_ema=False),
        curriculum=LinearPregeneratedCurriculum(enabled=False),
        pregenerated_loaders=loader_factory,
        dataset_manifest={"pregen": {}},
        device="cpu",
    )

    with pytest.raises(RuntimeError, match="online batch provider"):
        trainer.train_epoch()


def test_trainer_starts_online_provider_for_each_epoch(loader_factory):
    class FakeOnlineProvider:
        def __init__(self):
            self.epochs = []

        def start_epoch(self, epoch):
            self.epochs.append(epoch)

        def to_config(self):
            return {"kind": "fake-online"}

        def __call__(self):
            return TrainingBatch(
                strain=torch.ones(2, 2, 8),
                class_idx=torch.zeros(2, 2, dtype=torch.long),
                merger_token=torch.ones(2, 2, dtype=torch.long),
                source="ml4gw",
            )

    provider = FakeOnlineProvider()
    trainer = CastorTrainer(
        TinyCastor(),
        config=TrainerConfig(
            max_epochs=2,
            steps_per_epoch=1,
            use_ema=False,
        ),
        curriculum=LinearPregeneratedCurriculum(enabled=False),
        pregenerated_loaders=loader_factory,
        online_batch_provider=provider,
        dataset_manifest={"pregen": {}, "ml4gw": {}},
        device="cpu",
    )

    trainer.train_epoch()
    trainer.train_epoch()

    assert provider.epochs == [0, 1]
    assert trainer.training_config["online_source"] == {"kind": "fake-online"}
