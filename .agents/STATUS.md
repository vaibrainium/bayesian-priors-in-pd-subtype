# Status
Last updated: 2026-12-31 by Codex

## Current focus
The eight independent subgroup refits are excluded from the manuscript analysis. Use the pooled OFF and ON fits and their descriptive behavioral-group summaries.
Paired motor summaries complete locally. Joint results and fixed-state-per-visit comparison reviewed. The Mohammadi et al. paper is interpretive context. Further model work is deferred.
Patient-group GLM-HMM state plots are available in notebook 4.30, with OFF, ON, the four manual groups and a patient-level viewer. Final figures and source tables are in the run results/state_plots_2026-12-31_final/ folder.

Rebuilding the data pipeline from raw: every site compiled from raw files with checks (notebooks 0.02 Harvard,
0.03 Stanford, 0.04 Case Western, 0.05 UCLA + Perugini) into /mnt/pd-data/compiled/; per-subject profiles and an
interactive report in /mnt/pd-data/artifacts/subject_profiles/ (scripts/pipeline/subject_profiles.py).

## Active plans
- plans/2026-10-22-switch-pipeline-to-new-compiled.md : switch 0.10/0.20 to the new compiled data; approved 2026-10-30, in progress

## Recent reports (newest first, keep about 10)
- reports/2026-12-31-eight-refits.md documents eight independent fits ready for Hyak sync.
- reports/2026-12-31-subtype-state-count.md summarizes held-out pooled state-count gains across eight group-by-condition cells.
- reports/2026-12-31-subtype-gallery.md adds four behavioral groups to the main figure story.
- reports/2026-12-31-storyboard-html.md links the revised manuscript figure gallery.
- reports/2026-12-31-figure-direction.md maps presentation ideas from the earlier deck to the current results.
- reports/2026-12-31-paper-figures.md links manuscript outline and multi-panel draft figures.
- reports/2026-12-31-boundary-review.md documents the paired boundary check in notebook 4.31.
- reports/2026-12-31-block-switches.md summarizes posterior switching near block boundaries.
- reports/2026-12-31-visit-baseline.md compares M0 with fixed state per visit.
- reports/2026-12-31-joint-notebook.md documents the executed hypothesis walkthrough.
- reports/2026-12-31-joint-results.md verifies returned fits and motor contrasts.
- reports/2026-12-31-loky.md covers Hyak failure and parallel preflight.
- reports/2026-12-31-joint-pipeline.md covers paired motor contrasts and single-command Hyak launch.
- reports/2026-12-31-motor-labels.md maps previous motor labels to the four behavioral groups.
- reports/2026-12-31-state-review.md describes paired weight and occupancy contributions and alignment sensitivity.
- reports/2026-12-31-patient-group-state-plots.md : individual-fit psychometrics, aligned state weights, trial segments and occupancy plotted for all requested views.
- reports/2026-12-30-patient-group-glm-hmm-results.md : full fits verified, two states selected in both conditions, individual-model group summaries available.
- reports/2026-12-14-patient-group-glm-hmm-hyak.md : staged the 12-task array and verified local parity and the dedicated Hyak scratch path.
- reports/2026-12-14-patient-group-session-finetuning.md : verified the original pooled and per-session fit procedure, and fixed mutation of shared GLM-HMM starting weights.
- reports/2026-12-14-patient-group-glm-hmm-smoke.md : refactor parity and isolated pipeline verified for all 52 sessions.
- reports/2026-12-13-review-patient-analysis.md : shared processed data drops P22, the manual cohort is not wired in, and the history predictor is previous target side.
- reports/2026-10-30-prior-reversals.md : reversed prior-use sessions (PD 11/68, HC 3/19) are behaviour, not data:
  design correct, model-free, strongest in block 1 and fading; a code swap cannot produce them. Mirror image of prior users.
- reports/2026-10-21-colour-direction-check.md : decoding matches the pipeline and the lab's 2018 decoder; but the
  colour-specific prior effect is weak (shift .03-.09 vs .13 in Perugini 2016) and 10/125 sessions are significantly
  reversed, all as if the prior sat on the other colour. Needs the task code; not a decoding bug.

## Known issues
- Prior motor labels available for only 15 of 26 patients.
- Weight versus occupancy attribution depends on OFF and ON state matching.
- Colour-specific prior effect weak; about 1 in 6 sessions significantly reversed. Shown to be behaviour, not a
  logging error (reports/2026-10-30-prior-reversals.md); how analyses should treat them is open.
- 0.10 and 0.20 have been migrated and scratch-tested. The shared processed tables still come from the older run, so current analyses exclude P22 even though the rebuilt sessions both pass the design check.
- Existing analysis scripts use their original cohort loaders. The isolated GLM-HMM experiment reads config/patient-testing.yaml directly.
- No metadata values for Harvard HC11, HC14, HC15 (empty rows) or any Case Western patient; no rows for HC10, HC16,
  P2, P8, P10, P14-P16 (all rejected); COH off_med_first rows conflict.
- Stanford P14 OFF: 458/640 trials timed out, almost all at coherence < 100% (psychometric rests on 9-19 trials per
  low coherence).
- Design problems (two-prior sessions, prior changes between blocks) are flagged per block in compiled data; see
  docs/data-screening.md and select_blocks in src/utils/blocks.py.

## Decisions
- 2026-10-20: compiled data name sessions by subject + medication only; raw-name labels (Trem/Brady, prior) are not
  carried over (user request).
- 2026-10-20: UCLA eq files are practice blocks; UCLA explicit sessions are separate sessions (<id>_off_explicit);
  Perugini 2016 controls compiled apart (compiled/ucla/perugini/), 8 key-press + 4 eye-movement (user decision).
- 2026-10-21: superseded: UCLA healthy controls = all 10 Perugini key-press controls, as notebook 0.01 compiles them,
  in compiled/ucla/ (session_id = subject); the 4 eye-movement controls stay in compiled/ucla/perugini/, unused
  (plans/2026-10-21-ucla-keypress-controls.md).
- 2026-10-20: shareable reports/figures go to /mnt/pd-data/artifacts/ (user request).
- 2026-10-29: config/subject.yaml (user) drives subject rejections and MISC_BLOCK_EXCLUSION; excluded blocks are left
  out at compile (blocks.exclude_config_blocks; plans/2026-10-29-misc-block-exclusion.md). P2 is on the
  MoCA list; HC13 is rejected for DUAL_PRIOR_SUBJECTS; MoCA <= 26 subjects not on the
  list (P24, P7, LBR, P1, P11, P19) are kept by decision.
- 2026-10-30: accuracy screen rule (user): a subject passes if ANY session reaches min_easy_accuracy (patients: OFF or
  ON), config BEHAVIOR.easy_accuracy_rule: any_session (all_sessions restores the old rule); design screen still
  needs every session. Automatic screens alone: 55 -> 59 subjects (+AJL, P25, RSH, SKU), all still on
  PERFORMANCE_EXPDES_REJECT pending the user's review.
- 2026-10-30: config/subject.yaml now holds PERFORMANCE_EXPDES_REJECT, MOCA_REJECTION (moved from main.yaml
  moca_rejection), DUAL_PRIOR_SUBJECTS and MISC_BLOCK_EXCLUSION; 0.10, 0.20, a21 and subject_profiles read MOCA_REJECTION.
- 2026-10-29: empty metadata rows added to raw/session_metadata_detailed_all_data.csv for HC11, HC14, HC15 (user
  request; docs/data-screening.md).
- 2026-10-21: colour/direction coding checked and kept (reports/2026-10-21-colour-direction-check.md).
