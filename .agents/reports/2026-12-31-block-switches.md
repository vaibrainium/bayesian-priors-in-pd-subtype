# Report: Posterior switching around block boundaries
Date: 2026-12-31   Agent: Codex   Base commit: f46c1f8 plus local script
Plan: plans/2026-12-31-block-switches.md
## Question
Do held-out M0 switch posteriors rise around block changes?
## Findings
All 86 recorded boundaries are represented, with 44 OFF and 42 ON. Fifteen patients contribute per condition. Patient-mean transition probability at boundaries versus flanks is 0.1744% vs 0.1651% OFF and 0.2649% vs 0.1462% ON. Differences are +0.0093 and +0.1187 percentage points, with conditional bootstrap 95% intervals [−0.1485, 0.1878] and [−0.0339, 0.3185]. No clear boundary increase across patients.
## Reproduce
Run MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.block_switches. Results cited from results/block_switches_20261231T032807959337Z/summary.csv and coverage.csv under the existing run. Trial positions checked against staged choices, masks and stimulus. Transition pair posteriors normalize and their means reproduce held-out switch summaries for all 52 visits.
## Caveats
Every boundary is defined by recorded block number. Trial zero is the step into the new block. The descriptive comparator averages offsets −20 through −10 and +10 through +20. Bootstrap resamples patients within medication and conditions on the saved fits and boundaries. M0 has constant transitions, so an event-aligned posterior change would reflect choices conditional on that model. This analysis does not test an OFF/ON interaction or establish an event effect.
## Next steps
Use the profiles descriptively in the current analysis.
