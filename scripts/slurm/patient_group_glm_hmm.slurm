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
        env PYTHONPATH="$python_path" PD_COMPILED_DIR=/mnt/pd-data/compiled PD_OUTPUTS_DIR=/src/outputs \
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
        python3 "${entry[@]}" "$@"
}

python_path=/src
entry=(-m scripts.glm_hmm.patient_group_hyak)
# Import the snapshot by name so loky workers resolve fit by reference.
case "$1" in
    subtype-*) entry=(-m scripts.glm_hmm.subtype_hyak) ;;
    joint | joint-check | joint-summary)
        python_path="$2:/src"
        entry=(-c 'from joint_snapshot import main; main()')
        ;;
esac
case "$1" in
    subtype-stage) run_python stage "$2" ;;
    subtype-score) run_python score "$2" --task "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    subtype-finalize) run_python finalize "$2" --task "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    subtype-summary) run_python summarize "$2" ;;
    joint-check) run_python "$2" preflight --jobs 2 ;;
    joint) run_python "$2" "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    joint-summary) run_python "$2" finalize ;;
    stage | list) run_python "$@" ;;
    shard) run_python shard "$2" "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    finalize) run_python finalize "$2" --jobs "${SLURM_CPUS_PER_TASK}" ;;
    *) exit 2 ;;
esac
