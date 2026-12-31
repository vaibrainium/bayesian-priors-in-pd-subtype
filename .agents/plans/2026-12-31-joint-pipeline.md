# Plan: Joint patient pipeline
Status: done
Created: 2026-12-31 by Codex
Related reports: ../reports/2026-12-31-joint-pipeline.md, 2026-12-31-state-review.md, 2026-12-31-motor-labels.md
## Goal
One Hyak submission for paired model comparisons and individual phenotype summaries.
## Context
Use saved fit bundles and original patient folds.
## Assumptions
Two states fixed. Motor labels may only be available locally.
## Steps
- [x] 1. Implement joint models and patient-held-out scoring.
- [x] 2. Implement paired summaries and single Slurm launch.
- [x] 3. Smoke test, check dependencies and document.
## Out of scope
Live submissions, transfers, confirmatory phenotype validation.
## Log
