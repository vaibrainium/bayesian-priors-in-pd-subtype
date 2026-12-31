#!/usr/bin/env bash
set -eo pipefail
source "${PATIENT_GLM_HMM_ENV_FILE:-$HOME/bayesian-priors-in-pd-subtype/.env}"
set -u
root="${PATIENT_GLM_HMM_OUTPUT_ROOT:-$CLUSTER_DATA_PATH/experiments}"
base=patient-group-glm-hmm/20261214T182519654892Z-fit
for input in settings.json preprocessed/sessions.csv preprocessed/all_trials.parquet preprocessed/folds.csv; do
    [[ -s "$root/$base/$input" ]] || { echo "Missing $root/$base/$input" >&2; exit 1; }
done
worker="$PROJECT_ROOT/scripts/slurm/patient_group_glm_hmm.slurm"
[[ -r "$worker" && -r "$SIF_PATH" && -r "$PROJECT_ROOT/scripts/glm_hmm/subtype_hyak.py" ]]
run="$base/subtypes-$(date -u +%Y%m%dT%H%M%SZ)-$$"
logs="$root/$run/logs"
mkdir -p "$logs" "$PROJECT_ROOT/outputs"
git -C "$PROJECT_ROOT" rev-parse HEAD > "$root/$run/commit.txt"
submit_step() {
    local step="$1" id
    shift
    id=$(sbatch --parsable --job-name="pd_sub_$step" --output="$logs/${step}_%A_%a.out" \
        --error="$logs/${step}_%A_%a.err" "$@" "$worker" "subtype-$step" "/src/outputs/$run/analysis")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]] || return 1
    echo "$step $id" >> "$root/$run/jobs.txt"
    printf '%s\n' "$id"
}
echo "Results $root/$run"
stage=$(submit_step stage --cpus-per-task=1 --time=00:20:00)
score=$(submit_step score --array=0-47 --dependency="afterok:$stage" --kill-on-invalid-dep=yes)
finalize=$(submit_step finalize --array=0-3 --dependency="afterok:$score" --kill-on-invalid-dep=yes)
submit_step summary --cpus-per-task=1 --time=00:20:00 --dependency="afterok:$finalize" --kill-on-invalid-dep=yes >/dev/null
cat "$root/$run/jobs.txt"
