# Report: Independent group and medication fits
Date: 2026-12-31   Agent: Codex   Base commit: 5b1a339 plus local subtype workflow
Plan: plans/2026-12-31-eight-refits.md

## Summary
The launch pipeline reuses the original score_shard and finish_run functions.
It stages four paired cohorts and fits each medication separately with independently selected K.
The eight production selections await Hyak execution.

## Verification
Stage confirmed identical design frames for all 52 sessions.
Local smoke output outputs/subtype-smoke-1798691998 completed all 16 reduced shards,
four finalization tasks and eight bundles covering 52 individual session models.
The mock Slurm test verified that 48 production scoring tasks depend on staging,
four finalization tasks depend on scoring, and the final summary depends on finalization.
Smoke outcomes are for testing only.

## Reproduce
See docs/subtype-glm-hmm.md. Launch via scripts/slurm/submit_subtype_glm_hmm.sh.
No live job submission or data transfer performed.

## Caveats
Original folds restricted to each group leave four folds for each of the three larger groups.
Both good uses paired leave-one-out and is descriptive. Production convergence and runtime remain unverified.

## Production outcome and manuscript decision
Production run subtypes-20261231T044214Z-1704657 completed at fit commit 7bc9188.
Its analysis/state_counts.csv records K=1 in all eight cells under the one-standard-error rule.
Six cells had peak mean scores at K>1 in their state_selection.json.
The user excluded the independent subgroup refits from the manuscript analysis.
Keep the pooled OFF/ON results as the main analysis. Descriptive behavioral-group
comparisons from the pooled workflow are separate from these independent refits.
The production artifacts are retained as an archived analysis.
