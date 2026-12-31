#!/usr/bin/env bash
#SBATCH --job-name=patient_group_glm_hmm
#SBATCH --partition=ckpt-all
#SBATCH --account=walkerlab
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue

set -eo pipefail
source "${PATIENT_GLM_HMM_ENV_FILE:-${HOME}/bayesian-priors-in-pd-subtype/.env}"
set -u
output_root="${PATIENT_GLM_HMM_OUTPUT_ROOT:-${CLUSTER_DATA_PATH}/experiments}"
module load singularity >&2

run_python() {
    singularity exec \
        --no-mount /var/run/slurm,/var/spool/slurmd \
        --bind "${CLUSTER_DATA_PATH}:/mnt/pd-data:ro" \
        --bind "${PROJECT_ROOT}:/src" \
        --bind "${output_root}:/src/outputs" \
        --pwd /src "${SIF_PATH}" \
        env PYTHONPATH=/src PD_COMPILED_DIR=/mnt/pd-data/compiled PD_OUTPUTS_DIR=/src/outputs \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        python3 "${entry[@]}" "$@"
}

entry=(-m scripts.glm_hmm.patient_group_hyak)
case "$1" in
    joint) entry=("$2/source.py"); run_python "$2" "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    joint-summary) entry=("$2/source.py"); run_python "$2" finalize ;;
    stage | list) run_python "$@" ;;
    shard) run_python shard "$2" "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    finalize) run_python finalize "$2" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    *) exit 2 ;;
esac
