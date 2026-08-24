# Evaluation

`castor-eval` performs continuous H1/L1 inference, combines classification and
frame-coherence scores, clusters triggers, and optionally estimates a
time-slide background.

## Already-whitened input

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
  --score-threshold 2 \
  --frame-weight 4 \
  --cluster-threshold 0.35 \
  --seed 2026 \
  --device cuda
```

`--white` means the file is already whitened; it does not request whitening.
The factor of 32 is intentional for the paper data and reconciles PyCBC and
ML4GW whitening conventions.

## Colored input

Install `.[evaluation]`, omit `--white`, and choose a separate intermediate
path:

```bash
castor-eval \
  --inputfile /path/to/colored_strain.h5 \
  --debug-whitened-file /path/to/white_intermediate.h5 \
  --outputfile /path/to/triggers.h5 \
  --checkpoint /path/to/best.pt \
  --cache-file /path/to/cache.h5 \
  --weights raw \
  --no-input-instance-norm \
  --scale 32 \
  --seed 2026 \
  --device cuda
```

The default PyCBC preprocessing uses a 15 Hz low-frequency cutoff, 20 Hz
lower bandpass, and four-second whitening/filter durations.

## Checkpoint weights

`--weights auto` reads the checkpoint's declared inference policy. An
ensemble must resolve to one homogeneous policy. Requesting EMA from a raw-only
checkpoint, or mixing raw and EMA policies, is rejected. Paper checkpoints
trained with `--no-ema` should use raw weights.

## Cache provenance

The inference cache stores evaluator source hashes, package version,
checkpoint and input identities, architecture, preprocessing, ranking
parameters, seed, and deterministic setting. CASTOR reuses a cache only when
the schema is complete and all provenance matches. Output files receive the
same provenance.

Use `--force` only when intentionally replacing the selected cache and output
paths. Without it, mismatches produce a detailed error instead of silently
reusing incompatible results.

## Background time slides

Set a positive count to compute background events from cached per-detector
outputs:

```bash
castor-eval \
  --inputfile /path/to/white_strain.h5 \
  --outputfile /path/to/triggers_with_background.h5 \
  --checkpoint /path/to/best.pt \
  --cache-file /path/to/cache.h5 \
  --white \
  --weights raw \
  --no-input-instance-norm \
  --num-timeslides 10 \
  --timeslide-step 5 \
  --seed 2026 \
  --device cuda
```

Trigger times are stored as float64. Statistics and embedding-like arrays use
compact floating-point representations where precision does not control event
time.

## Output datasets

Zero-lag output contains `time`, `stat`, `var`, and `all_vals`. Time-slide
output additionally contains `bg_time`, `bg_stat`, and `bg_all_vals`, with
background livetime and offsets recorded as attributes.
