# Report: Held-out state-count gains by behavioral group
Date: 2026-12-31   Agent: Codex   Base commit: 5b1a339 plus local gallery updates
Plan: plans/2026-12-31-subtype-state-count.md

## Findings
Pooled held-out gains are summarized in results/paper_storyboard_20261231T043345464265Z/state_count_group_summary.csv and state_count_paired_summary.csv. OFF-bad/ON-good benefits from two versus one in 6/7 patients in both conditions, with mean gains 0.04384 OFF and 0.03029 ON bits per choice. OFF-good/ON-bad gains 0.01626 OFF and 0.03641 ON, with 6/8 and 4/8 patients improving, respectively. The better-prior condition has a larger two-versus-one gain in 3/7 and 5/8 patients in the two groups. Three-versus-two gains are smaller and mixed. These comparisons do not establish a subtype-specific state count.

## Reproduction and verification
Run MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.paper_figure_review. The function state_count_groups checks the 156 held-out rows per condition against original folds and observed trial counts. It exports patient scores, group summaries, paired contrasts and Extended Data Fig. 4 in the HTML. Verified eight embedded figures and the new PDF and table.

## Limits and next step
Group membership comes from related behavior and model fits remain medication-pooled. These results do not support immediate category-specific fits to explain better prior use. Both-good has only two patients.
