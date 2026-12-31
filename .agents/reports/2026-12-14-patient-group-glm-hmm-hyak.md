# Report: Hyak array for the patient-group GLM-HMM experiment
Date: 2026-12-14   Agent: Codex   Commit: 984d1a3 (base commit plus working-tree changes)
Plan: plans/2026-12-14-patient-group-glm-hmm.md

## Question
Can the existing serial experiment run as a retryable, isolated Hyak array with the same results?

## Summary
The Hyak launcher stages one immutable cohort/fold snapshot, submits a medication-by-K array, and chains finalization on success. Scoring, selection, and original finetuning are shared with the serial runner. Local parity and mocked submission passed. No actual cluster job was submitted.

## Findings
- VERIFIED: Full settings stage 12 tasks, OFF and ON crossed with K=1–6. Each task scores the existing 5 patient folds using 20 restarts. Source: full stage outputs/patient-group-glm-hmm/20261214T182519654892Z-fit/settings.json, .venv/bin/python -m scripts.glm_hmm.patient_group_hyak list 20261214T182519654892Z-fit.
- VERIFIED: The full stage compiled-input SHA-256 is 8fa8aa4eb32b75988d5c9c6bca21ccdb4289a7acdbdbfa12a76cca2a496c8026. It fingerprints the sorted session IDs and their compiled-file hashes. Source: staged preprocessed/sessions.csv and settings.json.
- VERIFIED: The local staged smoke's held-out scores, selected states, all session weights/transitions, and summary tables matched the serial smoke. Source: outputs/patient-group-glm-hmm/20261214T182639005129Z-smoke/results/ and the serial smoke path recorded in /tmp/patient-hyak-serial-final.log. Finalization rejected missing shards; completed shards and completed final results were skipped on retry.
- VERIFIED: A mocked sbatch captured the expected 0–11 array and afterok dependency. A mismatched input fingerprint stopped the launcher before sbatch. The real Slurm and Singularity commands are unavailable in this workspace.
- VERIFIED: The candidate comparison handles different state counts. The test used smoke shard models OFF K=1 and ON K=2 and produced two distances and one candidate assignment. Shared processed trial and session CSVs matched their original checksums.

## How to reproduce
From /src use .venv/bin/python -m scripts.glm_hmm.patient_group_hyak stage --smoke, take its run ID, and call the module with list RUN_ID, shard RUN_ID N for every listed N, and finalize RUN_ID. Compare results/ to .venv/bin/python -m scripts.glm_hmm.patient_group_experiment --mode smoke.

On Hyak, with the experiment code in the checkout and the same job environment as the original workflow, run:
```bash
PATIENT_GLM_HMM_EXPECTED_INPUTS=8fa8aa4eb32b75988d5c9c6bca21ccdb4289a7acdbdbfa12a76cca2a496c8026 \
  bash scripts/slurm/submit_patient_group_glm_hmm.sh
```
Requeue a run from its staged snapshot with the same command and --resume RUN_ID. The local snapshot is under outputs/patient-group-glm-hmm/RUN_ID/. On Hyak, rsync it into CLUSTER_DATA_PATH/experiments/patient-group-glm-hmm/RUN_ID/, then submit with --resume RUN_ID. Logs and results are saved there. The optional PATIENT_GLM_HMM_OUTPUT_ROOT overrides CLUSTER_DATA_PATH/experiments. The expected hash blocks the launch if Hyak's compiled files differ from the checked inputs.

## Caveats
The Slurm wrapper follows the existing partition, account, and Singularity setup, requests 20 CPUs, 64 GB and eight hours per job. The production runtime and remote mounts were not measured here. Candidate state assignments minimize predicted choice-probability distance on the observed design. They are diagnostics and do not establish state equivalence.

## Open questions and next steps
- [ ] User launches on Hyak. Verify full convergence and assess the state correspondence before interpreting model or group contrasts.
