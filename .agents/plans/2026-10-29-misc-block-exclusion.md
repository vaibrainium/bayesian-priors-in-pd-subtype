# Plan: Recompile with config MISC_BLOCK_EXCLUSION blocks left out
Status: done
Created: 2026-10-29 by Claude Code (Opus 5.5)
Related reports: reports/2026-10-21-colour-direction-check.md

## Goal
Blocks listed in config/subject.yaml MISC_BLOCK_EXCLUSION are left out at compile time (use = False, with the reason),
so those sessions have one prior throughout; recompile Harvard (0.02) and Stanford (0.03), regenerate the report.

## Context
- config/subject.yaml is the user's new (untracked) file; as written it did not parse (lists at column 0, `"k": v`
  pairs inside a list). Fixed minimally on 2026-10-29: indented lists, MISC_BLOCK_EXCLUSION as a mapping; keys and
  values unchanged. Original kept at the scratchpad (subject.yaml.orig).
- Keys are subjects; blocks belong to sessions. Resolution rule: a subject key applies to that subject's session whose
  trial blocks imply more than one prior (HC7 -> HC7, P22 -> P22_on, P8 -> P8_off); a session_id key applies directly.
  Index = 0-based position among the session's used trial blocks in time order.
- Miss check (non-rejected subjects): P2 at chance (52.9% / 50.0% at 100% coherence) and on main.yaml moca_rejection,
  not in PERFORMANCE_MOCA_EXPDES_REJECT; HC13 dual prior (own list); MoCA <= 26 not rejected: P24 20, P7 24, LBR 23,
  P1/P11/P19 26; no metadata: HC11, HC14, HC15, P2.

## Steps
- [x] 1. config: load subject.yaml as subject_config.
- [x] 2. blocks.exclude_config_blocks(blocks): resolve keys, mark use False + reason; error if a subject key matches 0
       or > 1 mixed sessions.
- [x] 3. 0.02, 0.03: call it after add_design; re-run; verify HC7 rr x3, P22_on rl x3, P8_off rl x3, every other
       session table unchanged.
- [x] 4. Regenerate subject report and READMEs; commit.

## Log
- 2026-10-29: created.
- 2026-10-29: done. 0.02/0.03 re-run: HC7 block 0 (none), P22_on block 0 (gl), P8_off block 1 (none) left out; HC7 rr x3,
  P22_on rl x3, P8_off rl x3 (480 trials each); every other Harvard/Stanford session table unchanged. Report
  regenerated; remaining mixed-prior sessions are P3_on and P33_off (both subjects rejected).
