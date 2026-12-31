# Report: Review of the current patient analysis
Date: 2026-12-13   Agent: Codex   Commit: 984d1a3
Plan: plans/2026-12-13-review-patient-analysis.md

## Question
How does the existing code evaluate patients OFF and ON, and what affects use of the manually supplied cohort in config/patient-testing.yaml?

## Summary
The recent scripts calculate per-session prior use or compare prior and neutral colours by group. The paired medication contrast is in notebook 2.20. None reads the manual cohort file. The default catalog still reads the older shared processed tables. The reversal audit mixes a processed-data cohort with rebuilt trial data.

## Findings
- VERIFIED: Current catalog includes 25 of the 26 configured IDs at the default 60% threshold and at 75%, 24 at 80%, and 23 at 90%. P22 is missing at all four thresholds, RDE also at 80% and 90%, and BER also at 90%. P22's legacy ON design error is .0625 against tolerance .05. Its rebuilt OFF and ON sessions both have zero error after the configured block exclusion. Source: catalog.load_trials, catalog._session_design, config/main.yaml, and prior_design_error on catalog.load_block_sessions(session_ids=['P22_off', 'P22_on']) filtered to trial phase.
- VERIFIED: At 75%, the old classifier agrees with the manual groups for 17 of 25 overlapping patients. This is a comparison of classification rules. It does not validate or invalidate the manual labels. The classifier uses a separate uncorrected coefficient test per session, counts reversed effects as no prior use, and computes no paired medication effect. Source: scripts/analysis/prior_use_categories.py, its main function with saves patched out, and config/patient-testing.yaml.
- VERIFIED: The reversal script's displayed target splits use valid trials after the RT cut, despite the label 'presented split'. On the shared baseline, its 75% run found 11 reversals over 81 sessions before correction, with 4 surviving Holm over all 81 logistic tests. This is a sensitivity check of the exploratory labels. Using every presented trial still gave the intended design in the flagged sessions. Source: scripts/analysis/prior_reversal_checks.py, main with saves patched, statsmodels multipletests(method='holm'), and a groupby on compiled trial phase rows with target and colour recorded.
- VERIFIED: The prior-use models in the recent scripts do not include raw colour-side or visit-order terms. The paired contrast in 2.20 compares prior-minus-neutral ON versus OFF, and section 2.31 audits the colour assignment separately. A difference in within-session classification can reflect precision or colour-side preference as well as a change in behaviour.
- VERIFIED: The term called rewarded_choice is signed target side. Correct choices already match the target and incorrect choices are flipped. The equality held on all 42,100 currently screened valid PD trials. The model then lags it within sessions. Source: src/utils/mcmc_cache.py prepare_trials and notebook 2.32 cell 5. Interpret its coefficient as previous target-side dependence.
- VERIFIED: The group psychometric script runs on current shared data. Its median paired parameter difference drops exact-zero pairs before computing the median. For a synthetic sample of seven zero differences and six +1 differences, the displayed median is 1 and the full paired median is 0. Source: scripts/analysis/group_psych_by_accuracy.py paired_test. Holm applies to alpha and beta within each threshold, not to the zero-coherence column, the site tests, or comparisons across thresholds.
- VERIFIED (synthetic): In any_session mode a subject with NaN in one session and 20% in the other clears the 75% check because NaN is not below threshold. No processed session currently has missing easy accuracy. Source: catalog.passing_subjects and catalog._session_accuracy('processed').

## What didn't work
- The participant medication-effects table expected by 2.32 is absent at the default catalog path in this workspace, so the notebook's cached phenotype results were reviewed in source only.

## How to reproduce
Use the project .venv and default data roots at the commit above, with the experiment YAML present and the October shared processed data mounted. With PYTHONPATH=/src, run each scripts.analysis main function under unittest.mock.patch.object(catalog, 'save_table') and patch save_figure for group_psych_by_accuracy. Call prior_reversal_checks.main(.75, 'outputs') or the other two main functions with 'outputs'. Compare each threshold's IDs to the flattened YAML and categories to neither / only OFF / only ON / both. Compare the reversal script's shown columns to means of target == prior_direction grouped by session_id and color == prior_color on all compiled trial-phase rows with both fields present. For the history check, compare (2*choice-1)*numpy.where(outcome.eq(1),1,-1) to 2*target-1 on catalog.load_trials().query("group == 'pd'"). For the median example call paired_test([0]*7 + [1]*6, [0]*13).

## Caveats
These checks describe the shared processed snapshot and the currently mounted compiled files. They do not reproduce the earlier October scratch report. The review covered the recent scripts and selected notebook entry points. No long fits, shared data writes, or analysis-code changes were made.

## Open questions and next steps
- [ ] Decide what the manual 'good' labels encode and which outcome will be used to evaluate them. If the same outcome defined the groups, comparisons of it are descriptive.
- [ ] Choose the dataset and explicitly account for all 26 IDs before running the experiment. The approved migration remains paused before step 7.
