# Report: Paired state changes
Date: 2026-12-31   Agent: Codex   Commit: 4fd27dd plus local analysis script
Plan: plans/2026-12-31-state-review.md

## Question
Do weight changes or occupancy changes account for the paired color coefficient difference?
## Summary
Within-state weights contribute more under current alignment in most patients.
This depends on state correspondence.
Treat as hypothesis generation.
## Findings
VERIFIED by command below. K2 beats K1 for 17/26 patients in each condition, equal-patient mean gains 0.01781 OFF and 0.02123 ON bits/trial. For each state, multiply ON minus OFF weight by mean occupancy and occupancy difference by mean weight, then sum across states. The components sum to the total within 1e-12 absolute plus NumPy default relative tolerance. Weight contribution exceeds occupancy in magnitude for 19/26 posterior and 20/26 Viterbi, 12/26 under both possible pairings for either metric. Posterior mean weight and occupancy terms are -1.043 and +0.068 OFF good/ON bad, +0.556 and +0.011 OFF bad/ON good.
## What didn't work
State matching sensitivity precludes a robust mechanistic claim.
## How to reproduce
Run .venv/bin/python scripts/analysis/review_state_changes.py from repo root using outputs/patient-group-glm-hmm/20261214T182519654892Z-fit/results/{fits/{off,on}/held_out_sessions.csv,state_plots_2026-12-31_final/{weights,occupancy}.csv}.
## Caveats
Manual selection, reused outcomes, separate fits, descriptive only. Reversing labels is a stress test. Coefficient summaries are not changes in choice probability.
## Open questions and next steps
- [ ] Compare shared and medication-specific emissions and transitions by paired patient-held-out prediction, including stable patient heterogeneity.
