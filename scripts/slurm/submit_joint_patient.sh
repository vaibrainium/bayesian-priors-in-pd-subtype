#!/usr/bin/env bash
# Run on Hyak from the updated checkout. No data transfer or login-node fits.
set -eo pipefail
source "${PATIENT_GLM_HMM_ENV_FILE:-$HOME/bayesian-priors-in-pd-subtype/.env}"
set -u
root="${PATIENT_GLM_HMM_OUTPUT_ROOT:-$CLUSTER_DATA_PATH/experiments}"
base=patient-group-glm-hmm/20261214T182519654892Z-fit
worker="$PROJECT_ROOT/scripts/slurm/patient_group_glm_hmm.slurm"
for input in preprocessed/{sessions,folds}.csv results/fits/{off,on}/model_final.pkl; do
    [[ -s "$root/$base/$input" ]] || { echo "Missing $root/$base/$input" >&2; exit 1; }
done
[[ -r "$SIF_PATH" && -r "$worker" && -r "$PROJECT_ROOT/scripts/glm_hmm/joint_patient.py" ]]
mkdir -p "$PROJECT_ROOT/outputs"
run="$base/joint-$(date -u +%Y%m%dT%H%M%SZ)-$$"
dir="$root/$run"
mkdir "$dir"
mkdir "$dir/logs"
git -C "$PROJECT_ROOT" rev-parse HEAD > "$dir/commit.txt"
cp "$PROJECT_ROOT/scripts/glm_hmm/joint_patient.py" "$dir/joint_snapshot.py"
echo "Results $dir"
check=$(sbatch --parsable --job-name=joint_check --cpus-per-task=2 --time=00:15:00 \
    --output="$dir/logs/check_%j.out" --error="$dir/logs/check_%j.err" \
    "$worker" joint-check "/src/outputs/$run")
check=${check%%;*}
[[ "$check" =~ ^[0-9]+$ ]]
echo "Worker check $check" | tee "$dir/jobs.txt"
array=$(sbatch --dependency="afterok:$check" --kill-on-invalid-dep=yes --parsable --job-name=joint_pd --array=0-35 \
    --output="$dir/logs/fit_%A_%a.out" --error="$dir/logs/fit_%A_%a.err" \
    "$worker" joint "/src/outputs/$run")
array=${array%%;*}
[[ "$array" =~ ^[0-9]+$ ]]
echo "Fit array $array" | tee -a "$dir/jobs.txt"
final=$(sbatch --parsable --job-name=joint_summary --cpus-per-task=1 --dependency="afterok:$array" \
    --kill-on-invalid-dep=yes --output="$dir/logs/summary_%j.out" --error="$dir/logs/summary_%j.err" \
    "$worker" joint-summary "/src/outputs/$run")
echo "Summary ${final%%;*}" | tee -a "$dir/jobs.txt"
