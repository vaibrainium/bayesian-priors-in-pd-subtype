# Plan: Switch the downstream pipeline (0.10 -> 0.20 -> analyses) to the new compiled data
Status: active (approved 2026-10-30; pause for user review after the scratch comparison, step 6)
Created: 2026-10-22 by Claude Code (Opus 5.5)
Related reports: reports/2026-10-21-colour-direction-check.md

## Goal
0.10 and 0.20 read the new per-site compiled data (compiled/<site>/sessions, notebooks 0.02-0.05) instead of the
old compiled/sessions/<stem>.parquet layout, and write processed/ tables with the same schema, so 0.30, 0.40 and every
1.x-4.x notebook and script keeps working unchanged.

## Context (survey of 2026-10-22)
- Analysis layer (1.10, 2.10-2.34, 3.10-3.50, 4.00-4.20, scripts/ddm, glm_hmm) reads only catalog.load_trials /
  load_metadata (processed stage) or processed datasets: no change needed if 0.20's outputs keep their schema.
- Must change:
  - 0.10: reads catalog.files("compiled_session") = compiled/sessions/*.parquet (old layout), hard-codes site lists,
    asserts data subjects == metadata subjects, filters eye-tracking by old file stems.
  - 0.20: removes prior == "eq" sessions (UCLA eq is now the practice phase inside the session), keys on
    session_filename / file_name (values change: "P1_off.parquet" instead of "P1_OFFmeds_rr.parquet").
  - catalog: "compiled_session" dataset points at the old folder; _compiled_session_accuracy raises if a subject has
    two biased sessions for one medication state (UCLA explicit sessions would trigger it).
- Retire: 0.00 (reads top-level raw .mat files that no longer exist) and 0.01 (replaced by 0.05 section 7).
- Audit scripts that read the compiled stage: a01 (parses the prior from old file names; obsolete), a08 (uses UCLA
  "eq" sessions; would read practice phase instead), a21 (uses _compiled_session_accuracy). a20 joins on file_name.
- Content differences the switch brings in (checked 2026-10-22):
  - data subjects not in raw metadata: HC10, HC11, HC14, HC15, HC16 (0.10's assert would fail);
  - metadata subjects with no data: CB1, JW, KR, MEG (Perugini eye-movement, excluded by config);
  - 6 explicit sessions (<id>_off_explicit) must be excluded from the main analysis;
  - 15268 practice trials in 92 sessions are now in the session tables (phase == "practice") and must be dropped;
  - P1 OFF loses its 42 practice trials (old compile included them); DCAM OFF present as before.

## Assumptions
- Processed outputs keep session_id = "<SUBJECT>_<OFF|ON>" for patients and "<subject>" for controls.
- Practice and explicit sessions are excluded from the main analysis; design screening stays at load time.

## Steps
- [x] 1. Archive 0.00 and 0.01 to notebooks/archive/ with a superseded note.
- [x] 2. catalog: load-time subject-list screen (PERFORMANCE_EXPDES_REJECT, MOCA_REJECTION, DUAL_PRIOR_SUBJECTS) in
       load_trials / load_metadata (subject_lists=None switches it off), with a warning when the automatic screens
       and the lists disagree; pipeline stages (0.20, 0.30, 0.40) and audits load with subject_lists=None.
- [x] 3. 0.10: build compiled_trials from load_block_sessions() (trial phase, no *_explicit), site from the data,
       printed reconciliation instead of the assert, no subject removal. 0.20: drop the eq filters and the MoCA removal.
- [x] 4. Small fixes: min_rt in ms (100); dissemination table 1 footnote.
- [x] 5. Scratch run: 0.10 and 0.20 on a scratch copy of compiled/ and a scratch processed/.
- [x] 6. Compare scratch processed/ with the current one; PAUSE for user review.
- [ ] 7. After approval: run 0.10, 0.20, 0.30, 0.40 for real; list stale model fits; commit.

## Out of scope
- Re-running model fits (DDM, GLM-HMM, MCMC); list which results become stale instead.

## Log
- 2026-10-22: created from the survey; awaiting approval.
- 2026-10-29: user decisions: HC11/HC14/HC15 get empty metadata rows (added to raw metadata); rejections now come from
  config/subject.yaml (PERFORMANCE_EXPDES_REJECT, MOCA_REJECTION incl. P2, DUAL_PRIOR_SUBJECTS = HC13; renamed
  2026-10-30) and 0.10/0.20 should apply all three (they apply only MOCA_REJECTION today); MISC_BLOCK_EXCLUSION is applied at compile. 0.00/0.01 and the scratch run still
  to be decided.
- 2026-10-30: steps 1-6 done (commits e50d3e1, 1e6c444 and this one). Scratch run (scratchpad sw/: copy of compiled/,
  empty processed/) vs current processed/: 117 of 120 shared sessions identical trial for trial (all and valid); HC7
  650->485, P22_ON 640->480, P1_OFF 690->648 (practice) as intended; 15 new sessions (HC10, HC11, HC14-HC16; P2, P8,
  P10, P14, P16 OFF/ON, formerly deleted in 0.20, now screened at load); metadata gains HC11, HC14, HC15; prior and
  site identical for shared sessions. Default load: 48 -> 53 subjects (+HC7, P22, HC11, HC14, HC15). The 7 two-prior
  sessions keep the old get_prior_condition label (rl) for 0.20 (P9_ON was gr in the old compile). PAUSED for user
  review before step 7.
- 2026-10-30: user asked to fix the prior rule. get_prior_condition now names every biased colour ("gr+rl", direction
  and colour None) instead of the first cell in target-then-colour order (which gave "rl"); it matches the compile's
  label for all 136 sessions. 0.10 keeps the 7 two-prior sessions as recorded; 0.20 leaves them out (no single prior to
  recode), so HC13, P9, P28, P29, P30, P32, P33 are no longer in processed/ (before: present with label rl, screened at
  load). Re-run scratch: shared sessions as before, default load unchanged (53 subjects, 54943 valid trials). Still
  PAUSED before step 7.
