# Report: Returned joint fits
Date: 2026-12-31   Agent: Codex   Fit commit: 49d6edc
Plan: plans/2026-12-31-joint-results.md

## Findings
Verified using .venv/bin/python scripts/analysis/review_joint_results.py against joint-20261231T025738Z-583270/summary and the historical motor labels in the same experiment. All 720 starts reported convergence and none of the 36 retained solutions triggered the boundary flag. Patient score means reproduce comparison.csv. M0 leads overall. M4 minus M0 averages −0.002040 TD and −0.000240 BD bits per choice, with Holm p=1. Minimum Holm p across five exploratory contrasts is 0.775058. Both groups have seven patients. OFF good / ON bad has descriptive M4 gain +0.001649. OFF bad / ON good has −0.003010. Grouping reused visual outcomes.

## Caveats and next steps
M0 full-fit dwell means are 810 and 280 trials from full_fit.csv. The stable baseline shares a latent class across both sessions while M0 resets between visits. Add a session-level static class baseline to isolate the predictive value of within-session switching. Optimizer success does not establish global optimality. Permutation results assume patient-label exchangeability and do not adjust for site.
