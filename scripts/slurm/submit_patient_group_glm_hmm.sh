#!/usr/bin/env bash
# Stage a fresh run on Hyak, then submit the array and its dependent finalization.
# Usage: PATIENT_GLM_HMM_EXPECTED_INPUTS=<sha256> bash scripts/slurm/submit_patient_group_glm_hmm.sh [--resume RUN_ID]
set -eo pipefail
source "${PATIENT_GLM_HMM_ENV_FILE:-${HOME}/bayesian-priors-in-pd-subtype/.env}"
set -u
output_root="${PATIENT_GLM_HMM_OUTPUT_ROOT:-${CLUSTER_DATA_PATH}/experiments}"
mkdir -p "$output_root" "${PROJECT_ROOT}/outputs"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
worker="${script_dir}/patient_group_glm_hmm.slurm"

if [[ $# -eq 0 ]]; then
    run_id="$(bash "$worker" stage)"
elif [[ $# -eq 2 && "$1" == --resume ]]; then
    run_id="$2"
else
    printf 'Usage: %s [--resume RUN_ID]\n' "$0" >&2
    exit 2
fi

verify=()
if [[ -n "${PATIENT_GLM_HMM_EXPECTED_INPUTS:-}" ]]; then
    verify=(--expected-inputs "$PATIENT_GLM_HMM_EXPECTED_INPUTS")
fi
listing="$(bash "$worker" list "$run_id" "${verify[@]}")"
read -r count <<< "$listing"
[[ "$count" =~ ^[1-9][0-9]*$ ]]
run_dir="${output_root}/patient-group-glm-hmm/${run_id}"
mkdir -p "${run_dir}/logs"
printf 'Run: %s\n%s\n' "$run_dir" "$listing"

array_id="$(sbatch --parsable --array="0-$((count - 1))" \
    --output="${run_dir}/logs/fit_%A_%a.out" --error="${run_dir}/logs/fit_%A_%a.err" \
    "$worker" shard "$run_id")"
array_id="${array_id%%;*}"
printf 'Submitted fit array %s\n' "$array_id"
final_id="$(sbatch --parsable --dependency="afterok:${array_id}" \
    --output="${run_dir}/logs/finalize_%j.out" --error="${run_dir}/logs/finalize_%j.err" \
    "$worker" finalize "$run_id")"
printf 'Submitted finalization %s\n' "${final_id%%;*}"
