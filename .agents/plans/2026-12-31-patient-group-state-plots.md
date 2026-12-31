# Plan: Plot patient-group GLM-HMM behavior and states
Status: done
Created: 2026-12-31 by Codex
Related reports: reports/2026-12-31-patient-group-state-plots.md, reports/2026-12-30-patient-group-glm-hmm-results.md

## Goal
Provide notebook-based inspection of psychometric functions, inferred state sequences, state weights and occupancy for OFF, ON, and the four manual patient groups.

## Context
The returned run 20261214T182519654892Z-fit has individual refits and pooled fits for both medication states. Notebook 4.10 already plots individual models aligned to their pooled reference.

## Assumptions
The four groups are BOTH_BAD, BOTH_GOOD, OFF_GOOD_ON_BAD and OFF_BAD_ON_GOOD. The last four phrases in the user's message denote the two paired medication-specific group names. Include both state-conditioned psychometric functions and trial segmentation. Use individual refits for the requested analysis and align session states to a common pooled reference for display.

## Steps
- [x] 1. Read the existing plotting code, verified results, and plotting skills.
- [x] 2. Build reusable data preparation and plots following notebook 4.10's individual-fit analysis, with explicit state matching and patient-level aggregation.
- [x] 3. Add a notebook exposing the OFF, ON, four-group, and individual-session views. Export readable figures and source tables to a new dated experiment folder.
- [x] 4. Verify state permutations, occupancy denominators, trial order and masked trials. Inspect the exported figures.
- [x] 5. Record assumptions, artifact paths and verification in the handoff.

## Out of scope
Refitting models, new rejection rules and group significance tests.

## Log
- 2026-12-31: Use the original prior-relative choice coding and six GLM features. Mean curves and occupancy summarize patients within medication, keeping paired medication rows explicit.
- 2026-12-31: Executed the notebook views, validated predictions and state mappings against all saved session models, and inspected the final exported figures. The final output folder uses the suffix state_plots_2026-12-31_final.
