# Quick start

CASTOR exposes two command-line entry points:

- `castor-train` trains the two-detector transformer from a mixture of
  pregenerated examples and ML4GW online injections.
- `castor-eval` performs continuous-data inference, trigger clustering, and
  optional time-slide background estimation.

Start by confirming that both commands are available:

```bash
castor-train --help
castor-eval --help
```

## Training overview

A standard run needs two input directories and a new checkpoint directory:

```bash
castor-train \
  --pregen-dir /path/to/pregenerated \
  --ml4gw-data-dir /path/to/ml4gw-backgrounds \
  --checkpoint-dir /path/to/checkpoints/run-001 \
  --max-epochs 500 \
  --steps-per-epoch 50 \
  --seed 2026 \
  --no-ema \
  --no-input-instance-norm \
  --device cuda
```

The production paper settings use raw weights. The output directory receives
`best.pt` and `last.pt` epoch-boundary checkpoints.

## Evaluation overview

Evaluate already-whitened continuous strain with:

```bash
castor-eval \
  --inputfile /path/to/white_strain.h5 \
  --outputfile /path/to/triggers.h5 \
  --checkpoint /path/to/best.pt \
  --cache-file /path/to/cache.h5 \
  --white \
  --weights raw \
  --no-input-instance-norm \
  --scale 32 \
  --seed 2026 \
  --device cuda
```

CASTOR validates the input, checkpoint architecture, preprocessing settings,
and cache provenance before reusing an existing result.

See [Training](training.md) and [Evaluation](evaluation.md) before starting a
production run.
