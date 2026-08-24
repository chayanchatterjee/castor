# Training

The standard training workflow mixes a dominant ML4GW online stream with
pregenerated PyCBC-whitened examples. The model is a two-class, two-detector
transformer with a frame-localization auxiliary loss.

## Paper configuration

```bash
castor-train \
  --pregen-dir /path/to/pregenerated \
  --ml4gw-data-dir /path/to/ml4gw-backgrounds \
  --checkpoint-dir /path/to/checkpoints/run-001 \
  --max-epochs 500 \
  --steps-per-epoch 50 \
  --epochs-this-run 500 \
  --seed 2026 \
  --no-ema \
  --no-input-instance-norm \
  --device cuda
```

The packaged paper configuration fixes:

- H1/L1 input at 2048 Hz with one-second model windows;
- component masses between 10 and 50 solar masses;
- SNR between 7 and 20;
- batch size 128;
- 500 epochs and 50 optimizer steps per epoch;
- OneCycleLR over the complete training plan;
- seed 2026 and deterministic algorithms;
- a pregenerated fraction ramping from 0.1 to 0.3 over 100 epochs;
- raw inference weights and disabled input instance normalization.

`--pregenerated-only` is an explicit ablation, not the standard workflow.

## EMA

EMA is enabled unless `--no-ema` is supplied. When enabled, validation uses
EMA weights temporarily and checkpoints include both raw and EMA model state.
The completed paper run disabled EMA, so its checkpoints declare raw inference
weights and evaluation must use `--weights raw` (or compatible `auto`).

## Checkpoints

After each epoch, CASTOR atomically writes `last.pt`; `best.pt` is replaced
when validation loss improves. Schema-3 checkpoints contain:

- model, optimizer, and OneCycleLR state;
- epoch, global step, and best validation metric;
- Python, NumPy, CPU Torch, and available CUDA RNG states;
- complete architecture, training, curriculum, and loader settings;
- source dataset manifests;
- raw/EMA inference-weight policy.

Only load trusted checkpoints because PyTorch checkpoint files may contain
pickled Python objects.

## Exact resume

Resume from the epoch-boundary `last.pt` without changing data or training
configuration:

```bash
castor-train \
  --pregen-dir /path/to/pregenerated \
  --ml4gw-data-dir /path/to/ml4gw-backgrounds \
  --checkpoint-dir /path/to/checkpoints/run-001 \
  --resume /path/to/checkpoints/run-001/last.pt \
  --max-epochs 500 \
  --steps-per-epoch 50 \
  --epochs-this-run 50 \
  --seed 2026 \
  --no-ema \
  --no-input-instance-norm \
  --device cuda
```

`--epochs-this-run` limits only the current process. It does not shorten the
checkpointed 500-epoch scheduler plan. Resume validation rejects incompatible
configuration, dataset identity, EMA policy, or checkpoint schema.

## Smoke test

Use a new output directory and a scheduler-compatible number of steps:

```bash
castor-train \
  --pregen-dir /path/to/pregenerated \
  --ml4gw-data-dir /path/to/ml4gw-backgrounds \
  --checkpoint-dir /tmp/castor-smoke \
  --max-epochs 2 \
  --steps-per-epoch 10 \
  --epochs-this-run 2 \
  --seed 2026 \
  --no-ema \
  --no-input-instance-norm \
  --device cuda
```
