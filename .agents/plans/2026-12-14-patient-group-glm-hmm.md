# Plan: GLM-HMM experiment for the hand-picked patient cohort
Status: done
Created: 2026-12-14 by Codex
Related reports: reports/2026-12-30-patient-group-glm-hmm-results.md, reports/2026-12-14-patient-group-glm-hmm-hyak.md, reports/2026-12-14-patient-group-session-finetuning.md, reports/2026-12-14-patient-group-glm-hmm-smoke.md, reports/2026-12-13-review-patient-analysis.md

## Goal
Fit separate OFF and ON GLM-HMMs for the manually selected patients. Preserve the four group labels and isolate all experiment outputs from the shared pipeline.

## Context
The shared processed tables still exclude P22 through the design screen. The rebuilt site-level files contain all 52 requested sessions with a single prior per session. P22 ON has 480 main-task trials after the existing compiled block exclusion.

## Assumptions
Use two pooled fits as the primary analysis, one per medication state, with each session kept as its own sequence. Summarize patient-level results by the four manual groups. Separate exploratory fits per group and medication can be added if those are the intended primary deliverables. Keep existing corrections already reflected in the compiled files. Skip all subject-level rejection screens.

## Steps
- [x] 1. Inspect the existing feature, fitting, and path code. Confirm all manual IDs and paired sessions exist in rebuilt data.
- [x] 2. After go-ahead, stage experiment-only preprocessing and write a roster, trial accounting and provenance manifest. Verify all 26 OFF/ON pairs are present.
- [x] 3. Reuse the XY__tgt feature set and session handling. Validate the fit and serialization with a small smoke run. Use the same patient-level folds for OFF and ON and keep validation patients out of fold initialization.
- [x] 3a. Connect the original pooled finetuning helper for one pooled model and one model per session within each medication condition. Verify original output schema and saved fits.
- [x] 3b. Reuse the fit and finetune code in a Hyak medication-by-K array with run-local staging and retryable shards. Verify staged inputs and local serial-to-array parity.
- [x] 4. After the user submits the Hyak jobs, verify the separate OFF and ON fits. Include a one-state comparison, record validation and convergence, and check whether states can be aligned before reporting paired state summaries.
- [x] 5. Verify outputs and summarize the four manual strata with patient-level paired comparisons and clear sample sizes.

## Out of scope
Changes to the shared data or outputs, automatic patient rejection, and agent-side cluster submission. Provide the Hyak submission command for the user.

## Log
- 2026-12-14: Read-only preflight verified 26 patients, 52 main-task sessions, and no missing OFF/ON pairs. Proposal presented before implementation or fitting.
- 2026-12-14: Reused the original recoding, session builder, EM fitter, and K-selection rule. The isolated smoke run verified all pairs and both medication fits. Filled missing current predictors only on masked trials. Next step is the full grid after approval.
- 2026-12-14: Matched the original pooled finetuning path for both medications. Copied shared initializers before session EM after a parity check exposed in-place updates. Verified both pooled fits and all 52 individual session fits in smoke mode.
- 2026-12-14: User asked to proceed with the Hyak setup. Existing code will be split into reusable scoring and finalization steps, then checked locally before providing the cluster command.
- 2026-12-14: Verified the 12-task Hyak launcher with mocked Slurm and verified local serial-to-array parity. The checkout has no Slurm or Singularity. Submission command and exact input fingerprint are in the Hyak report.
- 2026-12-14: Pointed the Hyak launcher at CLUSTER_DATA_PATH/experiments/patient-group-glm-hmm for inputs, shards, models and logs. Verified the resume path and scheduler destinations with mocked Hyak commands. GitHub remains the code sync method.
- 2026-12-30: Hyak login-node container startup failed on missing /var/run/slurm and /var/spool/slurmd mounts before submission. Added targeted --no-mount exclusions. Bash syntax and whitespace checks pass. Remote startup remains to be verified.
- 2026-12-30: Mount exclusions allowed Hyak Python startup, which then failed on an eager dill import in src/utils/basic.py. Deferred dill to load_model/save_model. Verified catalog import with dill blocked and staged run enumeration. The SIF may still have other dependency differences from the local environment.
- 2026-12-30: Received the completed full Hyak results, verified both K selections and all fits, checked state matching and wrote descriptive individual-model group tables. The original pooled-model summaries and individual-model summaries are documented explicitly in the final report.
