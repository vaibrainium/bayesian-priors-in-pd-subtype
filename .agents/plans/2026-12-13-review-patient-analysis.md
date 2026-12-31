# Plan: Review the current patient analysis
Status: done
Created: 2026-12-13 by Codex
Related reports: reports/2026-12-13-review-patient-analysis.md, reports/2026-10-30-prior-reversals.md

## Goal
Trace the current OFF/ON analysis and identify verified issues that matter for the patient experiment.

## Context
The pipeline migration is paused after its scratch comparison. The experiment branch adds config/patient-testing.yaml.

## Assumptions
Focus on the recent prior-use scripts, their shared data and fitting code, and relevant notebook entry points.

## Steps
- [x] 1. Read the handoff, prior reports, and applicable skills.
- [x] 2. Trace cohort selection, model fits, and outputs through the recent scripts and notebooks.
- [x] 3. Verify the highest-impact findings with read-only checks.
- [x] 4. Record the review and cite the code locations.

## Out of scope
Changing analysis code, rebuilding shared data, or running expensive fits.

## Log
- 2026-12-13: Review scoped to code relevant to the new patient groups.
