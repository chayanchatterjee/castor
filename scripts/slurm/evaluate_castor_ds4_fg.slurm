#!/bin/bash
#SBATCH --job-name=castor-ds4-fg
#SBATCH --output=castor-ds4-fg-%j.out
#SBATCH --error=castor-ds4-fg-%j.err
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

castor_repository="${CASTOR_REPOSITORY:-/home/chattec/CASTOR}"
castor_container="${CASTOR_CONTAINER:-/data/p_dsi/ligo/gw_container.simg}"
castor_results="${CASTOR_RESULTS_DIRECTORY:-/data/p_dsi/ligo/ML_MDC_results/GW-Whisper_IMBH_model}"
castor_checkpoint="${CASTOR_CHECKPOINT:?Set CASTOR_CHECKPOINT to the production best.pt}"
castor_input="${CASTOR_INPUT:-$castor_results/debug_white_ds4_fg_20Hz.hdf}"
castor_output="${CASTOR_OUTPUT:-$castor_results/output_triggers_CASTOR_ds4_fg.hdf}"
castor_cache="${CASTOR_CACHE:-$castor_results/zero_lag_embeddings_CASTOR_ds4_fg.hdf}"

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

"$castor_runtime" exec \
    --nv \
    --bind "$castor_repository:$castor_repository" \
    --bind /nobackup/user/chattec:/nobackup/user/chattec \
    --bind /data/p_dsi/ligo:/data/p_dsi/ligo \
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
    --scale 32.0 \
    --score-threshold 2.0 \
    --cluster-threshold 0.35 \
    --num-timeslides 0 \
    --timeslide-step 5.0 \
    --eval-workers 6 \
    --batch-size 1024 \
    --seed 2026 \
    --device cuda \
    --force
