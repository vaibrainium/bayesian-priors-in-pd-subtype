# Report: Four behavioral groups in the manuscript gallery
Date: 2026-12-31   Agent: Codex   Base commit: 5b1a339 plus local figure generator
Plan: plans/2026-12-31-subtype-gallery.md

## Findings
Figure 4 adds all paired model-estimated choice contrasts, decomposition for the two groups that change direction, and M4 versus M0 predictive gains. The OFF-good/ON-bad group has a mean −22.130 percentage-point change in prior-minus-equal choice probability (n=8), and OFF-bad/ON-good has +12.963 (n=7). Mean M4 gains are +1.649 and −3.010 millibits per choice, respectively. The decomposition attributes most of the average coefficient difference to the within-state term under current alignment.

## Reproduce and verify
Run MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.paper_figure_review. Numbers come from behavioral_groups.csv in results/paper_storyboard_20261231T042346056189Z, which joins the individual-fit review and joint held-out scores. The code verifies that the decomposition sums to the observed coefficient change. Confirmed seven embedded PNGs and seven linked PDFs and inspected the new panels.

## Caveats
Behavioral grouping used related trial outcomes and does not establish a subtype effect. Held-out predictions are held out from fitting but group assignment uses related outcomes from those patients. Choice-probability contrasts are conditional on zero orientation strength and choice history. Weight and occupancy attribution depends on state alignment. No refits or new significance tests.
