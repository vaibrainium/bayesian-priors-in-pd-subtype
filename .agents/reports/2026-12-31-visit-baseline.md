# Report: Fixed state per visit
Date: 2026-12-31   Agent: Codex   Base commit: 16f3eb7 plus local script
Plan: plans/2026-12-31-visit-baseline.md

## Question
Does M0 beat a baseline that can choose a different fixed strategy at each visit?
## Findings
Verified using OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.analysis.visit_static. Fits use the original five patient folds and shared choice weights and mixture proportions. Each visit independently integrates over its class. The likelihood agrees with direct calculation. All 100 starts converged. Under results/visit_static_20261231T032109832035Z/comparison.csv, M0 gains 0.004712 bits per observed choice over the visit-level baseline, 95% conditional patient-bootstrap interval [0.001078, 0.008624], improvement in 15 of 26 patients. The fixed patient class trails the visit-level model by 0.007032. Original M0 scores from joint-20261231T025738Z-583270, fit commit 49d6edc.
## Caveats
Intervals condition on fitted folds. Better prediction supports modeling within-visit state changes. It does not identify the cause or validity of individual decoded switches. The static baseline uses shared mixture proportions.
## Next step
Use Mohammadi et al. as interpretive context. Further model work is deferred.
