#!/bin/bash
#SBATCH --job-name=castor-train
#SBATCH --output=castor-train-%j.out
#SBATCH --error=castor-train-%j.err
#SBATCH --partition=interactive_gpu
#SBATCH --account=dsi_dgx_iacc
#SBATCH --qos=dgx_iacc
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --time=02-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80GB

set -euo pipefail

castor_repository="${CASTOR_REPOSITORY:?Set CASTOR_REPOSITORY to the CASTOR checkout}"
castor_container="${CASTOR_CONTAINER:?Set CASTOR_CONTAINER to the container image}"
castor_pregenerated_directory="${CASTOR_PREGENERATED_DIRECTORY:?Set CASTOR_PREGENERATED_DIRECTORY to the training dataset}"
castor_ml4gw_directory="${CASTOR_ML4GW_DIRECTORY:?Set CASTOR_ML4GW_DIRECTORY to the ML4GW background data}"
castor_checkpoint_directory="${CASTOR_CHECKPOINT_DIRECTORY:?Set CASTOR_CHECKPOINT_DIRECTORY to a run-specific output directory}"
castor_bind_paths="${CASTOR_BIND_PATHS:-}"
castor_epochs_this_run="${CASTOR_EPOCHS_THIS_RUN:-500}"
castor_resume_checkpoint="${CASTOR_RESUME_CHECKPOINT:-}"

for required_directory in \
    "$castor_repository" \
    "$castor_pregenerated_directory" \
    "$castor_ml4gw_directory"; do
    if [[ ! -d "$required_directory" ]]; then
        echo "Required directory does not exist: $required_directory" >&2
        exit 2
    fi
done

if [[ ! -f "$castor_container" ]]; then
    echo "Container does not exist: $castor_container" >&2
    exit 2
fi

if [[ ! "$castor_epochs_this_run" =~ ^[1-9][0-9]*$ ]]; then
    echo "CASTOR_EPOCHS_THIS_RUN must be a positive integer." >&2
    exit 2
fi

if command -v apptainer >/dev/null 2>&1; then
    castor_runtime="apptainer"
elif command -v singularity >/dev/null 2>&1; then
    castor_runtime="singularity"
else
    echo "Neither apptainer nor singularity is available." >&2
    exit 2
fi

castor_runtime_arguments=(
    exec
    --nv
    --bind "$castor_repository:$castor_repository"
)
if [[ -n "$castor_bind_paths" ]]; then
    castor_runtime_arguments+=(--bind "$castor_bind_paths")
fi

castor_resume_arguments=()
if [[ -n "$castor_resume_checkpoint" ]]; then
    if [[ ! -f "$castor_resume_checkpoint" ]]; then
        echo "Resume checkpoint does not exist: $castor_resume_checkpoint" >&2
        exit 2
    fi
    castor_resume_arguments=(--resume "$castor_resume_checkpoint")
elif [[ -e "$castor_checkpoint_directory/best.pt" || \
        -e "$castor_checkpoint_directory/last.pt" ]]; then
    echo "Refusing to overwrite an existing production checkpoint." >&2
    echo "Set CASTOR_RESUME_CHECKPOINT to resume, or choose a new" >&2
    echo "CASTOR_CHECKPOINT_DIRECTORY for a fresh run." >&2
    exit 2
fi

echo "Repository: $castor_repository"
echo "Container: $castor_container"
echo "Pregenerated data: $castor_pregenerated_directory"
echo "ML4GW backgrounds: $castor_ml4gw_directory"
echo "Checkpoints: $castor_checkpoint_directory"
echo "Epochs requested in this job: $castor_epochs_this_run"
echo "Resume checkpoint: ${castor_resume_checkpoint:-none}"

"$castor_runtime" "${castor_runtime_arguments[@]}" \
    "$castor_container" \
    env PYTHONPATH="$castor_repository/src" \
    python3 -c '
import torch
import ml4gw
import castor_gw

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable inside the training container.")

print("CASTOR version:", castor_gw.__version__)
print("ML4GW module:", ml4gw.__file__)
print("GPU:", torch.cuda.get_device_name(0))
'

"$castor_runtime" "${castor_runtime_arguments[@]}" \
    "$castor_container" \
    env PYTHONPATH="$castor_repository/src" \
    python3 -m castor_gw.cli.train \
    --pregen-dir "$castor_pregenerated_directory" \
    --ml4gw-data-dir "$castor_ml4gw_directory" \
    --checkpoint-dir "$castor_checkpoint_directory" \
    --max-epochs 500 \
    --steps-per-epoch 50 \
    --epochs-this-run "$castor_epochs_this_run" \
    --seed 2026 \
    --no-ema \
    --no-input-instance-norm \
    --device cuda \
    "${castor_resume_arguments[@]}"
