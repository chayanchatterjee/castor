# SLURM training

`train_castor.slurm` runs the validated mixed ML4GW/pregenerated CASTOR
workflow inside the cluster container. Its defaults match the completed paper
workflow:

- 500 epochs and 50 optimizer steps per epoch;
- global seed 2026;
- raw weights (`--no-ema`);
- input instance normalization disabled;
- ML4GW online batches mixed with pregenerated batches;
- strict dataset identities and resumable schema-3 checkpoints.

The container supplies PyTorch and ML4GW. CASTOR itself is loaded directly
from the repository's `src` directory, so a virtual environment is not
required.

## Fresh production run

From the repository root on the cluster:

```bash
sbatch scripts/slurm/train_castor.slurm
```

The default output directory is
`/nobackup/user/chattec/castor_checkpoints`. A fresh submission refuses to
start if `best.pt` or `last.pt` already exists there, preventing accidental
replacement of a previous run.

## Resume an interrupted run

Resume from the epoch-boundary `last.pt` checkpoint while retaining the full
500-epoch OneCycleLR plan:

```bash
sbatch \
  --export=ALL,CASTOR_RESUME_CHECKPOINT=/nobackup/user/chattec/castor_checkpoints/last.pt,CASTOR_EPOCHS_THIS_RUN=50 \
  scripts/slurm/train_castor.slurm
```

`CASTOR_EPOCHS_THIS_RUN` limits only the current job. It does not change the
checkpointed 500-epoch schedule. Re-submit the same command until the saved
epoch reaches 500.

## Overridable cluster paths

The validated defaults can be overridden at submission time:

```bash
sbatch \
  --export=ALL,CASTOR_CHECKPOINT_DIRECTORY=/nobackup/user/chattec/another_run,CASTOR_EPOCHS_THIS_RUN=25 \
  scripts/slurm/train_castor.slurm
```

Available variables are:

- `CASTOR_REPOSITORY`
- `CASTOR_CONTAINER`
- `CASTOR_PREGENERATED_DIRECTORY`
- `CASTOR_ML4GW_DIRECTORY`
- `CASTOR_CHECKPOINT_DIRECTORY`
- `CASTOR_EPOCHS_THIS_RUN`
- `CASTOR_RESUME_CHECKPOINT`

Do not change training flags or dataset paths when resuming. The strict
checkpoint validator rejects incompatible configuration or dataset identity.

## O3b evaluation

The evaluation template calls the packaged CASTOR evaluator and contains no
legacy script names. Supply the three run-specific files and cache location:

```bash
sbatch \
  --export=ALL,CASTOR_INPUT=/path/to/white_o3b.h5,CASTOR_OUTPUT=/path/to/triggers.h5,CASTOR_CHECKPOINT=/path/to/best.pt,CASTOR_CACHE=/path/to/cache.h5 \
  scripts/slurm/evaluate_castor_o3b.slurm
```

The paper training run disabled EMA and input instance normalization, so the
template explicitly selects raw weights and disables that normalization.

## MLGWSC-1 ds3 and ds4 evaluation

Four production templates cover the foreground and background files for
datasets 3 and 4. They use the validated paper settings: raw weights, disabled
input instance normalization, scale 32, score threshold 2.0, cluster threshold
0.35, seed 2026, and no time slides. The supplied background files provide the
background evaluation directly.

Set the production checkpoint once in the submission shell:

```bash
export CASTOR_CHECKPOINT=/path/to/production/best.pt
```

Submit the four independent jobs with:

```bash
sbatch scripts/slurm/evaluate_castor_ds3_fg.slurm
sbatch scripts/slurm/evaluate_castor_ds3_bg.slurm
sbatch scripts/slurm/evaluate_castor_ds4_fg.slurm
sbatch scripts/slurm/evaluate_castor_ds4_bg.slurm
```

The templates default to the validated cluster input and output filenames.
The following variables can override those defaults for a different cluster
layout or a non-destructive test run:

- `CASTOR_REPOSITORY`
- `CASTOR_CONTAINER`
- `CASTOR_RESULTS_DIRECTORY`
- `CASTOR_CHECKPOINT` (required)
- `CASTOR_INPUT`
- `CASTOR_OUTPUT`
- `CASTOR_CACHE`

Each job uses `--force`, so its selected output and cache paths are replaced.
Use distinct override paths when testing a new checkpoint.
