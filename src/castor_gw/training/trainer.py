"""Composable paper-consistent CASTOR trainer."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import torch
from torch import nn

from castor_gw.checkpoints import (
    build_checkpoint_payload,
    validate_resume_checkpoint,
)
from castor_gw.data.batches import TrainingBatch
from castor_gw.data.loaders import PregeneratedLoaderFactory
from castor_gw.data.pregenerated import (
    PreparedPregeneratedBatch,
    prepare_pregenerated_batch,
)
from castor_gw.reproducibility import (
    PROVENANCE_SCHEMA_VERSION,
    atomic_torch_save,
    capture_rng_state,
    load_torch_checkpoint,
    restore_rng_state,
)
from castor_gw.training.curriculum import LinearPregeneratedCurriculum
from castor_gw.training.ema import ExponentialMovingAverage
from castor_gw.training.losses import CastorLoss


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    """Optimizer, schedule, loss, and reproducibility configuration."""

    max_epochs: int = 500
    steps_per_epoch: int = 50
    learning_rate: float = 5e-4
    weight_decay: float = 1e-2
    one_cycle_pct_start: float = 0.1
    epsilon: float = 1e-6
    frame_sigma_tokens: float = 1.5
    frame_weight: float = 0.3
    use_ema: bool = True
    ema_decay: float = 0.999
    seed: int = 2026
    deterministic: bool = True

    def __post_init__(self) -> None:
        for name in ("max_epochs", "steps_per_epoch"):
            value = getattr(self, name)
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer.")
        for name in (
            "learning_rate",
            "frame_sigma_tokens",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite.")
        if (
            not isinstance(self.weight_decay, Real)
            or isinstance(self.weight_decay, bool)
            or not math.isfinite(float(self.weight_decay))
            or self.weight_decay < 0
        ):
            raise ValueError("weight_decay must be non-negative and finite.")
        if not 0.0 < self.one_cycle_pct_start < 1.0:
            raise ValueError("one_cycle_pct_start must be between zero and one.")


class CastorTrainer:
    """Train CASTOR while preserving exact resumability and EMA semantics."""

    def __init__(
        self,
        model: nn.Module,
        *,
        config: TrainerConfig,
        curriculum: LinearPregeneratedCurriculum,
        dataset_manifest: Mapping[str, Any],
        pregenerated_loaders: PregeneratedLoaderFactory | None = None,
        online_batch_provider: Any | None = None,
        online_source_config: Mapping[str, Any] | None = None,
        checkpoint_directory: str | Path | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.curriculum = curriculum
        self.dataset_manifest = dict(dataset_manifest)
        self.pregenerated_loaders = pregenerated_loaders
        self.online_batch_provider = online_batch_provider
        provider_config = {}
        if online_batch_provider is not None and hasattr(
            online_batch_provider, "to_config"
        ):
            provider_config = dict(online_batch_provider.to_config())
        provider_config.update(online_source_config or {})
        self.online_source_config = provider_config
        self.device = torch.device(device)
        self.checkpoint_directory = (
            Path(checkpoint_directory)
            if checkpoint_directory is not None
            else None
        )
        if self.checkpoint_directory is not None:
            self.checkpoint_directory.mkdir(parents=True, exist_ok=True)

        for name in ("kernel_size", "n_tokens"):
            if not hasattr(self.model, name):
                raise ValueError(f"model must declare {name}.")
        self.loss = CastorLoss(
            n_tokens=int(self.model.n_tokens),
            epsilon=config.epsilon,
            frame_sigma_tokens=config.frame_sigma_tokens,
            frame_weight=config.frame_weight,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.learning_rate,
            pct_start=config.one_cycle_pct_start,
            total_steps=config.max_epochs * config.steps_per_epoch,
        )
        self.ema = (
            ExponentialMovingAverage(self.model, decay=config.ema_decay)
            if config.use_ema
            else None
        )
        self.training_config = self._training_config()
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = math.inf
        self._pregenerated_iterator = None
        self._pregenerated_loader = None

    def _training_config(self) -> dict[str, Any]:
        architecture = {
            name: getattr(self.model, name, None)
            for name in (
                "n_detectors",
                "kernel_size",
                "n_tokens",
                "d_model",
                "n_layers",
                "n_heads",
                "num_classes",
                "input_instance_norm",
            )
        }
        result = asdict(self.config)
        result.update(
            {
                "schema_version": PROVENANCE_SCHEMA_VERSION,
                "curriculum": self.curriculum.to_dict(),
                "architecture": architecture,
                "pregenerated_data": (
                    self.pregenerated_loaders.to_config()
                    if self.pregenerated_loaders is not None
                    else None
                ),
                "online_source": self.online_source_config,
            }
        )
        return result

    def _next_pregenerated(self) -> PreparedPregeneratedBatch:
        if self._pregenerated_iterator is None:
            raise RuntimeError("Pregenerated loader has not been initialized.")
        try:
            raw_batch = next(self._pregenerated_iterator)
        except StopIteration:
            self._pregenerated_iterator = iter(self._pregenerated_loader)
            raw_batch = next(self._pregenerated_iterator)
        return prepare_pregenerated_batch(
            raw_batch,
            device=self.device,
            kernel_size=int(self.model.kernel_size),
            n_tokens=int(self.model.n_tokens),
            non_blocking=True,
        )

    def _draw_batch(self) -> TrainingBatch | PreparedPregeneratedBatch:
        if self.curriculum.choose_pregenerated(self.current_epoch):
            if self.pregenerated_loaders is None:
                raise RuntimeError("Pregenerated source selected without loaders.")
            return self._next_pregenerated()
        if self.online_batch_provider is None:
            raise RuntimeError("No online batch provider is configured.")
        batch = self.online_batch_provider()
        if not isinstance(batch, TrainingBatch):
            raise TypeError("online batch provider must return TrainingBatch.")
        return batch

    def train_step(
        self,
        batch: TrainingBatch | PreparedPregeneratedBatch,
    ) -> dict[str, float | str]:
        """Apply one optimizer, EMA, scheduler, and progress update."""
        self.optimizer.zero_grad(set_to_none=True)
        predictions = self.model(batch.strain.float())
        loss, metrics = self.loss(
            predictions,
            batch.class_idx,
            batch.merger_token,
        )
        loss.backward()
        self.optimizer.step()
        if self.ema is not None:
            self.ema.update(self.model)
        try:
            self.scheduler.step()
        except ValueError as error:
            raise RuntimeError(
                "OneCycleLR state is inconsistent with global_step."
            ) from error
        self.global_step += 1
        return {**metrics, "source": batch.source}

    def train_epoch(self) -> list[dict[str, float | str]]:
        """Run the configured number of optimizer steps for one epoch."""
        if self.current_epoch >= self.config.max_epochs:
            raise RuntimeError("Training has already reached max_epochs.")
        if self.online_batch_provider is not None:
            if not hasattr(self.online_batch_provider, "start_epoch"):
                raise TypeError(
                    "online batch provider must implement start_epoch(epoch)."
                )
            self.online_batch_provider.start_epoch(self.current_epoch)
        if self.pregenerated_loaders is not None:
            loader = self.pregenerated_loaders.training(self.current_epoch)
            self._pregenerated_loader = loader
            self._pregenerated_iterator = iter(loader)
        else:
            self._pregenerated_loader = None
            self._pregenerated_iterator = None
        self.model.train()
        metrics = [
            self.train_step(self._draw_batch())
            for _ in range(self.config.steps_per_epoch)
        ]
        self.current_epoch += 1
        return metrics

    def validate(self) -> float:
        """Return sample-weighted validation loss, using EMA when enabled."""
        if self.pregenerated_loaders is None:
            raise RuntimeError("Validation requires pregenerated loaders.")
        was_training = self.model.training
        backup = None
        if self.ema is not None:
            backup = {
                name: parameter.detach().clone()
                for name, parameter in self.model.named_parameters()
                if name in self.ema.shadow
            }
            self.ema.copy_to(self.model)

        loss_sum = 0.0
        sample_count = 0
        self.model.eval()
        try:
            with torch.no_grad():
                for raw_batch in self.pregenerated_loaders.validation():
                    batch = prepare_pregenerated_batch(
                        raw_batch,
                        device=self.device,
                        kernel_size=int(self.model.kernel_size),
                        n_tokens=int(self.model.n_tokens),
                        non_blocking=True,
                    )
                    predictions = self.model(batch.strain)
                    loss, _ = self.loss(
                        predictions,
                        batch.class_idx,
                        batch.merger_token,
                    )
                    batch_size = int(batch.strain.shape[0])
                    loss_sum += float(loss.detach().cpu()) * batch_size
                    sample_count += batch_size
        finally:
            if backup is not None:
                with torch.no_grad():
                    for name, parameter in self.model.named_parameters():
                        if name in backup:
                            parameter.copy_(backup[name])
            self.model.train(was_training)

        if sample_count == 0:
            raise RuntimeError("Validation loader produced no samples.")
        return loss_sum / sample_count

    def checkpoint_payload(self) -> dict[str, Any]:
        """Build a strict schema-3 epoch-boundary checkpoint."""
        ema_state = (
            self.ema.model_state_dict(self.model)
            if self.ema is not None
            else None
        )
        return build_checkpoint_payload(
            model_state_dict=self.model.state_dict(),
            ema_model_state_dict=ema_state,
            optimizer_state_dict=self.optimizer.state_dict(),
            scheduler_state_dict=self.scheduler.state_dict(),
            rng_state=capture_rng_state(),
            training_config=self.training_config,
            dataset_manifest=self.dataset_manifest,
            epoch=self.current_epoch,
            global_step=self.global_step,
            best_metric=self.best_metric,
        )

    def save_checkpoint(self, path: str | Path) -> None:
        """Atomically write a complete resumable checkpoint."""
        atomic_torch_save(self.checkpoint_payload(), path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Strictly restore all state required for exact continuation."""
        checkpoint = load_torch_checkpoint(path, map_location=self.device)
        if not isinstance(checkpoint, Mapping):
            raise TypeError("Checkpoint must contain a mapping.")
        validate_resume_checkpoint(
            checkpoint,
            expected_training_config=self.training_config,
            expected_dataset_manifest=self.dataset_manifest,
            use_ema=self.config.use_ema,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if self.ema is not None:
            self.ema.load_model_state_dict(
                self.model,
                checkpoint["ema_model_state_dict"],
            )
        self.current_epoch = int(checkpoint["epoch"])
        self.global_step = int(checkpoint["global_step"])
        self.best_metric = float(checkpoint["best_metric"])
        restore_rng_state(checkpoint["rng_state"])

    def fit(
        self,
        *,
        epochs_this_run: int | None = None,
    ) -> list[dict[str, float | int]]:
        """Train and validate, optionally limiting this process invocation."""
        if epochs_this_run is not None and (
            not isinstance(epochs_this_run, Integral)
            or isinstance(epochs_this_run, bool)
            or epochs_this_run <= 0
        ):
            raise ValueError("epochs_this_run must be a positive integer.")
        stop_epoch = self.config.max_epochs
        if epochs_this_run is not None:
            stop_epoch = min(
                stop_epoch,
                self.current_epoch + int(epochs_this_run),
            )

        history = []
        while self.current_epoch < stop_epoch:
            train_metrics = self.train_epoch()
            validation_loss = self.validate()
            improved = validation_loss < self.best_metric
            if improved:
                self.best_metric = validation_loss
            history.append(
                {
                    "epoch": self.current_epoch,
                    "global_step": self.global_step,
                    "validation_loss": validation_loss,
                    "train_loss": sum(
                        float(item["total"]) for item in train_metrics
                    )
                    / len(train_metrics),
                }
            )
            if self.checkpoint_directory is not None:
                if improved:
                    self.save_checkpoint(
                        self.checkpoint_directory / "best.pt"
                    )
                self.save_checkpoint(self.checkpoint_directory / "last.pt")
        return history
