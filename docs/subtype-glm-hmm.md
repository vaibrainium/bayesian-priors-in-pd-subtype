# Eight group-by-medication GLM-HMM fits

The four behavioral groups are fit independently in OFF and ON medication.
The launcher reads the staged 20261214T182519654892Z-fit inputs.
Staging verifies that each grouped session design matches the original design exactly.
The shared worker uses the original K = 1–6 grid, 20 starts, one-standard-error rule,
pooled finetune and session-wise refits at the selected K.

Each group retains the original patient folds after removing empty folds and renumbering.
OFF and ON share the same assignments. Both good uses two leave-one-patient-out folds.
Its selected K is exploratory because only one patient trains each fold.
The other groups have four nonempty original folds each.

After committing and syncing the scripts, run from the Hyak checkout:

```bash
bash scripts/slurm/submit_subtype_glm_hmm.sh
```

The launcher stages inputs, submits 48 group × medication × K scoring tasks,
runs four dependent finalization tasks (one per group, both medications),
and writes a consolidated table after successful finalization.
The printed subtypes-* folder contains logs and analysis/state_counts.csv.
Each analysis/GROUP/results/fits/{off,on}/model_final.pkl contains the pooled
fit and all session-wise refits for that category. Keep the checkout stable
while jobs are queued and running.

For a reduced local run, stage with
`python -m scripts.glm_hmm.subtype_hyak stage outputs/subtype-smoke-new --smoke`.
Run the same module with `score PATH --task N --smoke` for N=0–15,
then `finalize PATH --task N --smoke` for N=0–3, then `summarize PATH`.
Smoke selections are pipeline checks with shortened optimization and a restricted grid.
