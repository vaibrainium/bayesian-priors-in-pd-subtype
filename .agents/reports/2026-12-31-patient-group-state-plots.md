# Report: Patient-group GLM-HMM state plots
Date: 2026-12-31   Agent: Codex   Commit: 4fd27dd (base commit with working-tree plotting additions)
Plan: plans/2026-12-31-patient-group-state-plots.md

## Question
Show psychometric functions, state segments, GLM weights and occupancy for OFF, ON, and the four visually selected patient groups.

## Summary
Added notebooks/4.30-patient-group-glm-hmm-states.ipynb with executed figures and an editable individual-patient view. The reusable plotting module follows notebook 4.10's individual-fit weights, posterior occupancy, expected choices and Hungarian state matching. Source tables and PNG/PDF figures are in the run's results/state_plots_2026-12-31_final/ directory.

## Findings
- VERIFIED: All 52 individual session fits contribute. Six requested views cover OFF, ON, BOTH_BAD, BOTH_GOOD, OFF_GOOD_ON_BAD and OFF_BAD_ON_GOOD. Group sizes are 9, 2, 8 and 7 per medication. Source: select_sessions in scripts/analysis/plot_patient_group_glm_hmm.py against preprocessed/sessions.csv.
- VERIFIED: The source tables contain 624 fitted weights, 104 state occupancy rows, and 35,816 modeled trial rows, including 32,678 observed choices. Source: weights.csv, occupancy.csv and trials.parquet. For every session, posterior occupancy sums to one, and all observed choices retain the staged trial position after the original history warmup.
- VERIFIED: Each aligned emission prediction agrees with SSM's original category-1 log probabilities mixed by the original posterior. The aligned Viterbi path maps back exactly to the original path. Summed state visits equal the original decoded switch count plus one. Posterior-weighted colour influence is invariant to the relabeling. Source: direct per-session comparison of load_analysis outputs with model_final.pkl, expected_states, most_likely_states and observations.calculate_logits.
- VERIFIED: The notebook has nine executed code cells and fourteen embedded figures, covering six overview/segmentation pairs and one individual-patient overview/posterior pair. The export folder has twelve PNG/PDF pairs and source tables, with matching hashes of the two original final model bundles in provenance.json. Source: nbformat validation and image validation against the final output folder.
- VERIFIED: Inspected the exported group overview and state segmentation figures, then corrected typography and title spacing. Draft export folders remain alongside the final directory.

## What didn't work
The project environment lacks nbclient. Executed the notebook's actual Python cell sources directly with display capture using installed nbformat/IPython, then validated the saved notebook schema and embedded outputs.

## How to reproduce
From /src run:
```bash
MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.plot_patient_group_glm_hmm \
  --output-dir outputs/patient-group-glm-hmm/20261214T182519654892Z-fit/results/state_plots_new
```
The destination must be fresh to preserve prior outputs. Open notebooks/4.30-patient-group-glm-hmm-states.ipynb to rerun views or change SUBJECT in the individual-patient cell, which defaults to P18. The module has select_sessions, plot_overview, plot_state_sequences and plot_session entry points.

## Caveats
The four group labels follow the existing YAML. The user's six trailing phrases were interpreted as the two complete paired labels OFF good / ON bad and OFF bad / ON good alongside both bad and both good. State 1 starts as the stronger-motion state in the OFF pooled reference, ON is matched to that reference, and each individual is matched to its medication reference. This provides consistent display labels and leaves the evidence for behavioral equivalence to the displayed weights. Conditional state curves use mean weights with history set to zero, as in notebook 4.10. Actual/predicted psychometric bins are averaged within patient, then across patients. SEM is across patients. The decoded path spans masked gaps, which are shown grey. Occupancy excludes masked choices. Individual models, state parameters and their uncertainty differ between sessions, so descriptive state matches alone do not establish a common strategy.

## Open questions and next steps
- [ ] Review these figures with the user before deciding which state contrasts to analyze further.
