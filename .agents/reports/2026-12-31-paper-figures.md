# Report: Manuscript figure review
Date: 2026-12-31   Agent: Codex   Base commit: 5b1a339 plus local script
Plan: plans/2026-12-31-paper-figures.md
## Deliverable
Six multi-panel figures and HTML narrative in results/paper_review_20261231T035942253001Z under the existing fit run. The primary figures show cohort and behavior, fitted states, and prediction. Extended Data depicts phenotypes, boundary profiles, and fit checks.
## Reproduction
Run MPLBACKEND=Agg .venv/bin/python -m scripts.analysis.paper_figure_review. Input paths and data transformations are in that script. Draft journal guidance checked against Nature Human Behaviour preparing your material and AIP formatting pages.
## Verification
Visually inspected the six final PNGs and validated the embedded images and linked PDFs. Initial typography inherited repository settings and was corrected with a scoped export script reset. The page uses Nature-style sizing for review. Exact production formats, ethics, acquisition details and source-data availability require author verification.
## Next step
Review the main versus Extended Data allocation and confirm the task protocol before drawing a task schematic.
