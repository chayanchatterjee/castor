# Cluster and SLURM workflows

Portable templates live in `scripts/slurm`. They contain scheduler directives
for the paper cluster, so adapt partition, account, QoS, GPU, memory, and time
directives to another site before submission.

## Container execution

The templates expect PyTorch, ML4GW, and other scientific dependencies in an
Apptainer or Singularity image. CASTOR is loaded directly from the repository:

```bash
env PYTHONPATH="$CASTOR_REPOSITORY/src" \
  python3 -m castor_gw.cli.train --help
```

This avoids creating a virtual environment inside a container that may lack
`ensurepip` and avoids reinstalling the container's CUDA stack.

## Training submission

```bash
export CASTOR_REPOSITORY=/path/to/castor
export CASTOR_CONTAINER=/path/to/container.sif
export CASTOR_PREGENERATED_DIRECTORY=/path/to/pregenerated
export CASTOR_ML4GW_DIRECTORY=/path/to/ml4gw-backgrounds
export CASTOR_CHECKPOINT_DIRECTORY=/path/to/checkpoints/run-001

sbatch scripts/slurm/train_castor.slurm
```

If filesystems are not visible inside the container, set
`CASTOR_BIND_PATHS` to a comma-separated Apptainer bind specification. For an
interrupted job, set `CASTOR_RESUME_CHECKPOINT` to `last.pt` and optionally
limit that submission with `CASTOR_EPOCHS_THIS_RUN`.

## Evaluation submissions

The repository includes templates for O3b and MLGWSC-1 dataset 3/4 foreground
and background products. The dataset templates share:

```bash
export CASTOR_REPOSITORY=/path/to/castor
export CASTOR_CONTAINER=/path/to/container.sif
export CASTOR_RESULTS_DIRECTORY=/path/to/ds3-and-ds4
export CASTOR_CHECKPOINT=/path/to/checkpoints/best.pt
```

Submit independently:

```bash
sbatch scripts/slurm/evaluate_castor_ds3_fg.slurm
sbatch scripts/slurm/evaluate_castor_ds3_bg.slurm
sbatch scripts/slurm/evaluate_castor_ds4_fg.slurm
sbatch scripts/slurm/evaluate_castor_ds4_bg.slurm
```

The production evaluation templates use `--force`; select unique cache and
output paths for tests. See `scripts/slurm/README.md` for every environment
variable and the O3b command.

## Smoke-test sequence

Before a long allocation:

1. verify the container exposes CUDA and imports Torch and ML4GW;
2. run `python3 -m castor_gw.cli.train --help` through `PYTHONPATH`;
3. submit a two-epoch, ten-step training smoke run to a new directory;
4. inspect `best.pt` and `last.pt` for schema 3, raw/EMA policy, epoch, global
   step, curriculum, and online-source identity;
5. run one short evaluation with separate cache and output paths.
