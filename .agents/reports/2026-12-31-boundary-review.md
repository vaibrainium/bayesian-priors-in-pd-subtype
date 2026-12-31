# Report: Paired block-boundary review
Date: 2026-12-31   Agent: Codex   Base commit: f46c1f8
Plan: plans/2026-12-31-boundary-review.md

## Findings
Verified in notebook 4.31, section on block boundaries. The event windows from block_switches_20261231T032807959337Z align to staged all_trials.parquet. All 86 events change recording file while retaining phase and recorded prior. Stanford contributes 38 OFF and 36 ON, Harvard 6 OFF and 6 ON. Fifteen patients contribute paired profiles. Mean paired ON minus OFF boundary-minus-flank contrast +0.1094 percentage points, 7/15 positive. Leave-one-patient-out range +0.0438 to +0.1860. Conditional paired percentile bootstrap interval [−0.128, +0.354] from 10,000 resamples.

## Reproduction and limits
Execute the added boundary cells in notebook 4.31 after regenerating tables with scripts/analysis/block_switches.py if needed. They use existing M0 fits from 49d6edc. Notebook cells executed through IPython and schema validated. Block labels do not establish break durations. Coverage excludes sites without recorded boundaries, and the event contrast does not establish an effect of medication. No paper model or new fit used.

## Next steps
Retain the boundary result as exploratory in the current analysis.
