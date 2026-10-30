# Report: Are the reversed prior-use sessions a data error?
Date: 2026-10-30   Agent: Claude Code (Opus 5.5)   Commit: af83754
Plan: none (follow-up to reports/2026-10-21-colour-direction-check.md)

## Question
`scripts/analysis/prior_use_categories.py` finds PD sessions whose choices shift significantly *away* from the
favoured side for the prior colour. The user asked whether the data are wrong.

## Summary
The reversals are in the raw-decoded data, they don't depend on the model, and they are not a logging error that can
be fixed. Every reversed session presents the designed 75:25 / 50:50 split on the logged colours. The reversal shows
model-free at 0% coherence, in both halves of the session, and from the first block, and it fades by block 4. Swapping
the colour or side codes, consistently or per site, only renames colours and sides; it cannot turn prior use into a
reversal. A swapped correct/error code would put 100%-coherence accuracy near 0, and it is about 0.92. Reversed
sessions are the mirror image of prior-using ones: the subject treats the 50:50 colour as if it carried the prior.
Confidence: high that this is behaviour, not data.

## Findings
- VERIFIED: 87 sessions at the 75% screen (scratch pipeline): PD 18 uses / 11 reversed / 39 n.s., HC 9 / 3 / 7
  (categorical-coherence logit, p < .05). About 2 reversed per group would be expected by chance. Source:
  `prior_reversal_checks.py`.
- VERIFIED: design is correct in every reversed session: prior colour 74.7-75.9% of targets to the favoured side,
  equal colour 49.7-50.6%.
- VERIFIED: P(choose favoured) at 0% coherence, session means: prior users prior .638 / equal .404; reversed
  .441 / .624; n.s. .525 / .521. The two classes mirror each other. Prior users also push the 50:50 colour *away*
  from the favoured side, which an ideal observer would not do. This suggests a learned colour-side contrast rather
  than a base rate on one colour.
- VERIFIED: the reversal holds in both session halves for all 14 sessions. In block-recorded sessions it is largest
  in block 1 and close to 0 by block 4 (HC3 -.46 -> .00; HC11 -.35 -> -.08; P6 OFF -.26 -> -.05; prior minus equal
  colour, P(favoured) at 0 and 13% coherence). This looks like slow correction of a wrong initial mapping.
- VERIFIED: practice blocks were 50:50 for both colours (48-52%) in the reversed sessions that have practice, so they
  don't seed the wrong mapping.
- VERIFIED: no colour-specific perceptual asymmetry. Accuracy by colour x side at 100% coherence is .909-.929, at 35%
  .725-.791 (both colours slightly better rightward).
- VERIFIED: prior use by prior condition: gl .37, rr .26, gr .13, rl -.01 (logit coefficient means). 11 of the 14
  reversals are in gr/rl sessions. The red -> right coefficient over sessions is +.11 (t = 1.53, p = .13), the same
  trend as the red-right association noted on 2026-10-21. It is not significant on its own.
- VERIFIED (reasoning): the target generator and col5 use the same colour, because the 75:25 split shows on the logged
  colour. So any one-to-one display/log colour mismatch is a relabelling, and so is a 4000/4001 swap, because choice
  is inferred from target + correctness. Neither can produce a reversal. Only a correct/error swap could, and that
  contradicts 100% accuracy. This supersedes the "display vs logged colour mismatch" suspicion in the 2026-10-21
  report.
- SUSPECTED: subjects learn a colour-side contrast ("one colour left, the other right"). Some form it backwards early,
  possibly helped by a pre-existing red-right preference. Patients and controls both do it.

## What didn't work
- Carry-over from the first session's prior: fits P22, P24 and MAR, but not P6, P1, P17, P18, P23, CG or DP, and
  single-session controls reverse too (also in the 2026-10-21 report).

## How to reproduce
Scratch pipeline outputs (0.10 / 0.20 run into the scratchpad; step 7 of plans/2026-10-22-switch-pipeline-to-new-compiled.md
not yet run for real):
`PD_PROCESSED_DIR=<scratch>/sw/processed PD_COMPILED_DIR=<scratch>/sw/compiled PD_ARTIFACTS_DIR=<scratch>/sw/artifacts .venv/bin/python -m scripts.analysis.prior_reversal_checks --accuracy 0.75`
and `... -m scripts.analysis.prior_use_categories`. Outputs: `<root>/prior_use/reversal_checks.csv`, `categories.csv`.

## Caveats
- Per-session tests are uncorrected; 0%-coherence rates rest on about 120-175 trials per session.
- UCLA and Case Western sessions are one block each, so the block trend is from Harvard and Stanford only.
- `prior_use_categories.py` uses linear coherence; the categorical model here also flags RBA OFF (p = .035) and
  agrees otherwise (17/17 uses, 10/10 reversed).

## Open questions and next steps
- [ ] Decide how analyses treat reversed sessions: as low prior use (current) or as a separate "mis-mapped" class.
- [ ] Model the contrast idea: fit prior colour and equal colour shifts separately, or add a colour-side term.
- [ ] Rerun both scripts after the real 0.10-0.40 run.
