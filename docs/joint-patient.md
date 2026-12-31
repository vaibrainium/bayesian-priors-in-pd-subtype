# Paired OFF and ON comparisons

## Local individual-fit analysis
From the repository root, run `MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.paired_motor_states`.
It uses the existing local motor_labels_2026-12-31.csv under results. If absent, first run
`.venv/bin/python scripts/analysis/patient_motor_labels.py` with both historical UPDRS exports mounted.
Each run writes a new results/paired_motor_* folder. Changes are ON minus OFF.
State 1 uses the original OFF high-evidence reference from notebook 4.30.
Occupancy averages posterior probabilities over observed choices. Viterbi runs include masked time and
session edges. The zero-evidence contrast is prior minus equal choice probability with history zero,
averaged with each session's fitted occupancy. Weight and occupancy contributions use the midpoint identity.
The seven exploratory TD minus BD tests permute patient labels over all 3,432 assignments. Intervals use
10,000 within-group patient bootstrap draws. Holm correction covers all seven endpoints.
Only the two dominant labels enter tests. Changes by visual group are descriptive.

## Hyak

Sync code via GitHub, including the updated Slurm worker and src/utils/basic.py. If the previous manual
Hyak fixes still appear in git diff, inspect them before pulling. Preserve local edits with a path-specific
stash if necessary. The updated worker contains the mount workaround and basic.py contains the lazy import.
The input folder is experiments/patient-group-glm-hmm/20261214T182519654892Z-fit under CLUSTER_DATA_PATH.
It requires preprocessed/{sessions,folds}.csv and results/fits/{off,on}/model_final.pkl.
Clinical metadata stays local.

From the updated checkout on Hyak run
```bash
bash scripts/slurm/submit_joint_patient.sh
```
The launcher prints a new joint-* folder and three job IDs. Monitor with `squeue -u "$USER"`.
A two-worker preflight imports joint_snapshot.py and runs short M0 and stable fits. The array waits for its success. Check logs/check_*.err if it fails.
Each model uses six tasks, five original held-out patient folds and a separate all-patient fit.
Tasks use 20 parallel starts. Slurm runs the summary only after all 36 tasks succeed.
Check logs/ for failed tasks. A fresh submission creates a fresh directory.
The run snapshots the fitter and records the checkout commit. Keep the checkout stable until completion.

| Model | Medication-dependent parameters |
|---|---|
| M0 | None |
| M1 | All six GLM coefficients per state |
| M2 | State transition probabilities |
| M3 | GLM coefficients and transitions |
| M4 | Prior coefficient only |
| stable | None, one latent class shared across both sessions of a patient with no switching |

The fitter reads only saved design rows, masks, choices and feature names from the bundles.
K is fixed at two based on the earlier cohort analysis. SSM forward-backward supplies exact gradients
for bounded L-BFGS-B optimization (logits and weights within ±15). Each HMM session resets with
a common fitted initial distribution. The stable baseline integrates over the pair jointly.
The highest training likelihood among converged starts is retained. Review diagnostics.csv for
boundary solutions and convergence counts. This joint optimizer differs from the prior EM pipeline.

summary/comparison.csv reports mean patient scores and gains over M0 in bits per observed choice.
Each patient's score pools likelihood across both sessions before dividing by total observed choices.
Intervals resample patients conditional on fixed folds and fitted parameters. They omit training variation.
patient_scores.csv has the individual scores. full_fit.csv contains descriptive full-data parameters.
held_out_posteriors.csv uses held-out patients' choices for posterior decoding, separate from predictive scores.
State order follows OFF stimulus weight within each fit. M3 especially can exchange ON state identities.
Look for label instability across folds before interpreting mechanisms. These comparisons are exploratory
given prior state selection, visual cohort selection and the lack of an independent validation cohort.

For a local numerical and orchestration check run
`OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.glm_hmm.check_joint_patient`.
This uses temporary files and two optimizer iterations. Its scores have no scientific interpretation.
