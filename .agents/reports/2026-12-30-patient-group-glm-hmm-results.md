# Report: Returned Hyak patient-group GLM-HMM results
Date: 2026-12-30   Agent: Codex   Commit: 4fd27dd (base with local mount/import fixes and review script)
Plan: plans/2026-12-14-patient-group-glm-hmm.md

## Question
Did the full Hyak experiment complete, and what do the OFF/ON models and individual refits show?

## Summary
Both conditions select two states by the recorded one-SEM rule. Both pooled fits and all individual refits are readable and reach the configured stopping tolerance. The individual model summaries give the expected directional pattern in the two groups with different OFF/ON labels. These are descriptive checks in a visually selected cohort.

## Findings
- VERIFIED: The final bundles contain 26 session models per medication, with session IDs exactly covering the staged manifest. All 156 held-out session-by-K scores per medication are finite and agree with the staged patient fold assignments. State selection recomputed from those scores reproduces the saved results. Source: scripts/analysis/review_patient_group_glm_hmm.py against run 20261214T182519654892Z-fit.
- VERIFIED: The one-SEM rule selects K=2 for OFF and ON. The unconstrained best score is K=5 OFF and K=6 ON. Held-out improvement from K=1 to K=2 is .01771 bits/trial OFF and .02104 ON. Thus two states are the parsimonious selection rather than the maximum-score models. Source: results/fits/{off,on}/state_selection.json and held_out_sessions.csv.
- VERIFIED: All retained fold fits stop before the 7000-iteration cap; the largest retained count is 1014 OFF and 956 ON. All 52 session traces are finite, have a final absolute objective change below 1e-4, and stop before the 2500-iteration cap; maxima are 335 OFF and 65 ON. Pooled refits stop after 46 and 7 iterations, with final objective changes 7.50e-5 and 5.45e-5. Recomputed session log likelihoods match session_training.csv. Source: fold_*_training.csv, final_training.csv, session_training.csv and model_final.pkl via the verifier. This establishes the stopping criterion, not certainty of a global optimum.
- VERIFIED: The two pooled state stimulus weights are 5.805 and 1.774 OFF, and 1.009 and 3.792 ON. All four colour weights are positive (.424, .192 OFF; .238, .195 ON). Candidate matching swaps numeric labels: OFF1->ON2, OFF2->ON1, with common-design probability RMSE .0685 and .0902. The stronger-evidence state has a different stimulus weight across conditions, so matched labels do not imply identical strategies. Source: model_final.pkl and results/summaries/state_match_candidates.csv.
- VERIFIED: Mean individual-model occupancy-weighted colour changes (ON minus OFF, log-odds) are +.034 BOTH_BAD (n=9), -.975 OFF_GOOD_ON_BAD (n=8), +.567 OFF_BAD_ON_GOOD (n=7), and +.065 BOTH_GOOD (n=2). Medians are +.147, -1.030, +.188 and +.065. These were newly derived from the session models. Source: results/review_2026-12-30/individual_group_changes.csv.
- VERIFIED: The original results/summaries/session and paired tables summarize the pooled model evaluated within each session. They do not summarize individual parameter refits. Those pooled weights limit the possible colour summary in each condition. Source: patient_group_experiment.finalize_medication and a direct posterior-weighted recomputation.
- VERIFIED: The pooled ON transition matrix implies state dwell means of approximately 360 and 1023 trials, against approximately 112 and 113 OFF. The pooled decoder assigns no switches in 19 of 26 ON sessions and 11 of 26 OFF sessions. The individual decoders yield no switches in 6 ON and 1 OFF sessions. Source: transition matrices and decoder outputs in the verifier. These model-dependent descriptions require care because states differ across fits and masked gaps remain in the timeline.

## What didn't work
No downloaded job log contains a detected traceback or error. The prior mount and dill startup failures were resolved before jobs 44968077 and 44968078 were submitted. The original summary tables alone do not answer the individual-refit question, so separate dated review tables were written.

## How to reproduce
Run .venv/bin/python -m scripts.analysis.review_patient_group_glm_hmm from /src with the downloaded run under outputs/patient-group-glm-hmm/20261214T182519654892Z-fit. The review output directory is created exclusively to preserve results. If rerunning, provide a new --output-dir path. The command reads the original fits and writes session_measures.csv, individual_paired_changes.csv and individual_group_changes.csv.

## Caveats
The four labels were supplied after visually selecting patients, so concordance of the group direction with these same data is exploratory. No group significance tests were added. BOTH_GOOD contains two patients and cannot support a precise group claim. State matching and numerical convergence alone do not establish strategy equivalence, identification, or causal medication effects. The review summaries retain the original feature scaling and prior-relative coordinates.

## Open questions and next steps
- [ ] Inspect individual state weights and occupancy plots before interpreting the apparent switching and prior-use changes as mechanisms.
