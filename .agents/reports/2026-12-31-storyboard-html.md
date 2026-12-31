# Report: Revised manuscript figure gallery
Date: 2026-12-31   Agent: Codex   Base commit: 5b1a339 plus local figure generator
Plan: plans/2026-12-31-storyboard-html.md

## Deliverable
Open results/paper_storyboard_20261231T041947153705Z/paper_review.html under the original patient-group fit run. It contains the outline, three revised main figures, three Extended Data figures and vector PDF links.
## Changes
Added an illustrative task timeline and abstract cue mapping. Split the state-specific psychometric curves onto shared scales. Added diagrams for the state model and the fixed-patient, fixed-visit and switching comparisons. Replaced the illustrative session-refit sequence with the held-out M0 posterior trace for the same example, P18. The main figure no longer opens with site counts.
## Reproduce and verify
Run MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.paper_figure_review. Verified the six embedded PNGs match their on-disk exports and the six PDF links resolve. Inspected the revised main panels at review size. The earlier HTML folder was preserved.
## Caveats
The task schematic is illustrative and uses no timings or numeric base rates. Confirm protocol details across sites before submission. There were no model refits.
