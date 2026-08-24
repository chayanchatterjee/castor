# Reproducibility and provenance

CASTOR treats reproducibility as saved state plus validated identity, not only
as a global seed.

## Global determinism

Training and evaluation default to seed 2026 and deterministic algorithms.
CASTOR seeds Python, NumPy, Torch CPU, and every available CUDA device;
disables cuDNN benchmarking; enables deterministic cuDNN behavior; and sets a
deterministic cuBLAS workspace configuration when applicable.

`--non-deterministic` is an explicit performance opt-out. Exact numerical
identity can still depend on hardware, drivers, PyTorch/ML4GW versions, and
operations without deterministic implementations.

## Validation

The validation subset, ordering, and injected SNRs are deterministic for a
given dataset and seed. Training loader order changes by epoch through a
documented seed offset and stride. Online ML4GW generation is reseeded at each
epoch.

## Resume state

Schema-3 checkpoints save all state required at an epoch boundary:

- model and optional EMA model state;
- optimizer and OneCycleLR scheduler state;
- Python, NumPy, Torch CPU, and CUDA RNG states;
- complete training, architecture, curriculum, and loader settings;
- source dataset identities;
- epoch, global step, best metric, and inference-weight policy.

Resume rejects a checkpoint when any required state, configuration, or data
identity differs.

## Evaluation provenance

Cache reuse is keyed by more than dataset presence. Provenance includes the
checkpoint and input-file identity, evaluator source hashes, model
architecture, whitening and scaling choices, ranking statistic parameters,
seed, and determinism. Incompatible cache or output reuse fails with a list of
differences unless the user deliberately supplies `--force`.

## Content hashing

Training dataset SHA-256 calculation and evaluation input SHA-256 calculation
are enabled by default. `--no-dataset-sha256` and `--no-input-sha256` reduce
startup cost for very large files, but size/path/mtime identity is weaker than
a content digest.

## Paper choices

The completed paper run uses:

- component masses from 10 to 50 solar masses;
- 500 epochs and 50 steps per epoch;
- seed 2026;
- raw weights (`--no-ema`);
- disabled input instance normalization;
- scale 32 for PyCBC/ML4GW whitening reconciliation;
- no glitch-overlay or six-class compatibility branches.

Record the Git commit, container digest, checkpoint SHA-256, dataset manifests,
and exact command with every reported result.
