# Figure direction from the earlier manuscript
Date: 2026-12-31. Agent: Codex. Analysis base commit: 5b1a339.
Plan: plans/2026-12-31-figure-direction.md

## What the earlier figures do well

The first slide teaches the reader the Glass-pattern task before showing fitted curves. The trial sequence and two colour conditions explain what the participant sees and how colour conveys a prior. The second slide progresses from participant behavior to a directly interpretable choice-probability contrast and then to uncertainty. The GLM-HMM slide teaches the model by putting psychometric curves inside state boxes, showing transition arrows, and retaining common axes across state panels. The supplemental slide makes sensitivity to individual patients visible.

Sources are Figures_20260907 (1).pptx slides 1–6 and FigureCaptions_9__14_2026.docx sections for figures 1–5. Embedded slide images were inspected locally. Full slide rendering was unavailable. Earlier sample sizes, fitted values, model comparisons and significance statements are historical and should stay outside the updated draft. The caption's placeholder timings and prior percentages should be verified against the protocols and staged cohort.

## Main figure storyboard

| Figure | Proposed panels | Takeaway and evidence |
|---|---|---|
| 1. The colour cue and paired behavior | a, Compact trial sequence with fixation, targets, Glass pattern, response and feedback. b, Two example stimuli and the verified cue–base-rate mapping. c–d, Matched OFF and ON psychometric panels. e, Paired prior-minus-equal choice probability at zero evidence, clearly labeled as an individual-fit estimate with history set to zero. | Orient the reader to the task and show patient variation before introducing latent states. Use patient-level means and the current 26 paired patients. Move the site breakdown to a cohort table. Correct “motion” in the current gallery to “orientation” after confirming the protocol across sites. |
| 2. Two choice strategies and their dynamics | a, Two-state schematic with labeled inputs and self- and cross-state transitions. b–c, One same-scale psychometric panel per state with two prior curves. d, Coefficient plot for all six weights. e, Paired state-1 posterior occupancy using held-out M0. f, Compact decoded timeline. | The shared states differ prominently in orientation sensitivity. Use full-data M0 for the schematic curves and coefficients. Use a held-out M0 timeline if possible so the occupancy and sequence illustrate the same model. If retaining the current individual-fit example, label it prominently and state the selection rule. |
| 3. Predictive tests of alternative explanations | a, Model schematic comparing one class per patient, one class per visit and switching within visits. b, Patient-level held-out gains and intervals for those baselines. c, Medication hypothesis matrix for M0–M4. d, Paired held-out gains relative to M0. | Lead with the within-visit comparison. M0 gains 0.004712 bits per observed choice over the visit-static baseline, conditional bootstrap interval [0.001078, 0.008624], with 15/26 patients improving. Medication-specific models yield no overall improvement. Source: visit-baseline and joint-results reports. |

## Extended Data and priorities

- State-count grid and convergence. Mark the selected two-state solution and keep held-out scores on one scale.
- The four visual behavior groups and the historical TD/BD labels. Show paired estimates and the direct subtype contrast with an interval rather than an assortment of within-group significance markers. Keep intermediate and missing labels visible in a coverage table. The current TD/BD comparison has seven patients per group.
- Block-boundary profile, paired patient panels and leave-one-patient-out sensitivity. The existing analysis covers 15 patients and 86 file boundaries with the same recorded prior. It does not test prior changes.
- Candidate optional figure if the authors want to foreground prior use. Show the continuous probability shift for equal versus prior colour at zero evidence by state, with patient variation and a clearly defined reference history. This preserves the intuitive idea of the old color-sensitive occupancy panel while avoiding occupancy values defined by a group-specific significance gate.

## Caption approach

Use a finding-led title and a panel-by-panel legend. For each quantitative panel specify the sample, unit of replication, aggregation, model and fit level, coding, uncertainty, and any masking or exclusions. Use the same two cue colours throughout the task and behavior panels, with distinct line styles. For latent states use consistent state encodings across diagrams, curves and time series. Expand TD and BD in legends. Distinguish within-state prior coefficients, posterior occupancy and predicted prior-minus-equal probability.

## What to discuss next

Decide whether the manuscript is primarily about latent strategies or the motor-subtype hypothesis. The updated prediction results support the former. A direct, independently validated subtype interaction would be needed for the latter to carry the main claim. Keep earlier mixed effects and DDM results out of the updated figure sequence pending independent confirmation on an aligned cohort and specification. No new estimates or refits were generated for this review.
