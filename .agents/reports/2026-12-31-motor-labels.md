# Report: Prior motor categories by manual group
Date: 2026-12-31   Agent: Codex   Commit: 4fd27dd plus local script
Plan: plans/2026-12-31-motor-labels.md
## Question
How do earlier motor categories overlap the behavioral groups?
## Summary
Use the existing OFF exam trem_vs_brady_type as in notebooks 0.30 and 2.27.
Keep intermediate and missing separate.
The labels match across both UPDRS exports.
## Findings
VERIFIED by script below. Among 26 patients, 7 tremor, 7 bradykinetic, 1 intermediate, 11 missing. OFF bad/ON good has 3 tremor among 4 typed, OFF good/ON bad has 1 among 4.
## What didn't work
Older accuracy-60 metadata did not fill missing labels.
## How to reproduce
Run .venv/bin/python scripts/analysis/patient_motor_labels.py using the named sessions and UPDRS files in the script. Exclusive output outputs/patient-group-glm-hmm/20261214T182519654892Z-fit/results/motor_labels_2026-12-31.csv. For repeat checks omit the final export line.
## Caveats
All UCLA and Case Western patients in this subset lack labels. Descriptive only.
## Open questions and next steps
- [ ] Check availability of independent motor exams before broader inference.
