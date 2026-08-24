#!/bin/bash
#SBATCH --job-name=castor-o3b
#SBATCH --output=castor-o3b-%j.out
#SBATCH --error=castor-o3b-%j.err
#SBATCH --partition=interactive_gpu
#SBATCH --account=dsi_dgx_iacc
#SBATCH --qos=dgx_iacc
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --time=01-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80GB

set -euo pipefail

castor_repository="${CASTOR_REPOSITORY:?Set CASTOR_REPOSITORY to the CASTOR checkout}"
castor_container="${CASTOR_CONTAINER:?Set CASTOR_CONTAINER to the container image}"
castor_bind_paths="${CASTOR_BIND_PATHS:-}"
castor_input="${CASTOR_INPUT:?Set CASTOR_INPUT to the whitened O3b HDF5 file}"
castor_output="${CASTOR_OUTPUT:?Set CASTOR_OUTPUT to the output HDF5 file}"
castor_checkpoint="${CASTOR_CHECKPOINT:?Set CASTOR_CHECKPOINT to best.pt}"
castor_cache="${CASTOR_CACHE:?Set CASTOR_CACHE to the cache HDF5 file}"

for required_file in "$castor_container" "$castor_input" "$castor_checkpoint"; do
    if [[ ! -f "$required_file" ]]; then
        echo "Required file does not exist: $required_file" >&2
        exit 2
    fi
done

if [[ ! -d "$castor_repository/src/castor_gw" ]]; then
    echo "CASTOR repository is invalid: $castor_repository" >&2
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

"$castor_runtime" "${castor_runtime_arguments[@]}" \
    "$castor_container" \
    env PYTHONPATH="$castor_repository/src" \
    python3 -m castor_gw.cli.evaluate \
    --inputfile "$castor_input" \
    --outputfile "$castor_output" \
    --checkpoint "$castor_checkpoint" \
    --cache-file "$castor_cache" \
    --white \
    --weights raw \
    --no-input-instance-norm \
    --score-threshold 2.0 \
    --cluster-threshold 0.35 \
    --num-timeslides 10 \
    --timeslide-step 5.0 \
    --eval-workers 6 \
    --batch-size 1024 \
    --seed 2026 \
    --device cuda \
    --force
