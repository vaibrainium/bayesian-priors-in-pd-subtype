# Report: Joint model launch and paired patient summaries
Date: 2026-12-31   Agent: Codex   Commit: 4fd27dd plus working-tree scripts
Plan: plans/2026-12-31-joint-pipeline.md

## Question
Can the paired analyses be run together with a single Hyak submission?
## Summary
Individual-fit analysis completed locally. New joint comparisons are ready for Hyak.
A Slurm array feeds an afterok summary. No live jobs submitted.
## Findings
- VERIFIED in results/paired_motor_20261231T023651176339Z/exploratory.csv under the source run below. TD and BD each n=7, changes +0.264647 and −0.124427 for occupancy-weighted prior, difference +0.389073, percentile 95% interval [−0.514294,1.275640], exact p=0.444639, Holm p=1 across seven tests. All seven adjusted p values equal 1. Changes.csv reproduces prior individual weighted stimulus and color changes.
- VERIFIED with scripts/glm_hmm/check_joint_patient.py. All six likelihoods agree with enumeration on short masked pairs and gradients agree with numerical derivatives. All 36 truncated tasks summarized, production rejects smoke shards. Mock sbatch and singularity shell functions verified array range, dependency and dispatch.
## What didn't work
The local container has no live Hyak verification. Full fits and cluster runtime remain untested.
## How to reproduce
Follow docs/joint-patient.md from repository root for commands, models, tests and outputs. Inputs in outputs/patient-group-glm-hmm/20261214T182519654892Z-fit. Run MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.paired_motor_states and OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.glm_hmm.check_joint_patient.
## Caveats
Small selected sample, site-dependent missing labels, provisional matching and exchangeability assumptions. Exploratory intervals omit model estimation uncertainty. No independent replication.
## Open questions and next steps
- [ ] After user sync and launch, inspect convergence, held-out gains and matching across folds.
