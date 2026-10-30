"""Checks on sessions whose choices shift away from the favoured side for the prior colour ("reversed" prior use).

Run on the compiled block sessions (raw-decoded sides and colours, before 0.20 recodes anything), trial phase, valid
trials above the reaction-time floor, sessions with a single-colour prior of the subjects passing the default
screens at `--accuracy`. Per session:

- presented split: share of targets on the favoured side for the prior colour and the equal colour (design check);
- prior use, model-free: P(choose favoured) at 0% coherence for each colour, Fisher exact test between them;
- prior use, model-based: logit fav ~ C(signed coherence) + is_prior_colour on trials below 100% coherence
  (categorical coherence, so no assumption on the curve's shape), coefficient and p; also per half session;
- per block (block-recorded sites): P(choose favoured) at 0 and 13% coherence, prior colour minus equal colour;
- practice: share of practice targets on the trial prior's favoured side per colour.

Pooled across sessions: accuracy per colour x target side x coherence (perceptual asymmetry check), and the
raw red -> right coefficient by prior condition (colour-side preference check).

Writes <root>/prior_use/reversal_checks.csv and prints the summaries.

    .venv/bin/python -m scripts.analysis.prior_reversal_checks [--accuracy 0.75] [--root artifacts|outputs]
"""

import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from config import main_config
from src.data_io import catalog

SINGLE_PRIORS = ("gr", "gl", "rr", "rl")
ALPHA = 0.05


def logit(formula, data):
    """Logistic fit; falls back to linear coherence when categorical coherence is separable."""
    try:
        return smf.logit(formula, data=data).fit(disp=0)
    except Exception:
        return smf.logit(formula.replace("C(scoh)", "scoh"), data=data).fit(disp=0)


def session_checks(d, practice):
    pc, pdir = d.prior_color.iloc[0], d.prior_direction.iloc[0]
    d = d.assign(fav=(d.choice == pdir).astype(float), isprior=(d.color == pc).astype(float),
                 scoh=np.where(d.target == pdir, 1, -1) * d.coherence, right=(d.choice == "right").astype(float),
                 red=(d.color == "red").astype(float), rscoh=np.where(d.target == "right", 1, -1) * d.coherence)
    shown = d.groupby("isprior").target.apply(lambda t: (t == pdir).mean())
    zero = d[d.coherence == 0].groupby("isprior").fav.agg(["sum", "size"])
    _, fisher_p = stats.fisher_exact([[zero.loc[1, "sum"], zero.loc[1, "size"] - zero.loc[1, "sum"]],
                                      [zero.loc[0, "sum"], zero.loc[0, "size"] - zero.loc[0, "sum"]]])
    low = d[d.coherence < 100]
    fit = logit("fav ~ C(scoh) + isprior", low)
    half = np.arange(len(low)) < len(low) / 2
    row = {"prior": d.prior.iloc[0], "shown_fav_prior": shown[1], "shown_fav_equal": shown[0],
           "p_fav_0_prior": zero.loc[1, "sum"] / zero.loc[1, "size"], "p_fav_0_equal": zero.loc[0, "sum"] / zero.loc[0, "size"],
           "fisher_p": fisher_p, "coef": fit.params["isprior"], "p": fit.pvalues["isprior"],
           "coef_1st_half": logit("fav ~ C(scoh) + isprior", low[half]).params["isprior"],
           "coef_2nd_half": logit("fav ~ C(scoh) + isprior", low[~half]).params["isprior"],
           "red_right_coef": logit("right ~ C(scoh) + red", low.assign(scoh=low.rscoh)).params["red"]}
    near = d[d.coherence <= 13].groupby(["block", "isprior"]).fav.mean().unstack()
    for block, diff in (near[1] - near[0]).items():
        row[f"block{int(block)}_diff_0_13"] = diff
    if len(practice):
        shown_practice = practice.dropna(subset=["color", "target"]).assign(isprior=lambda p: p.color == pc).groupby("isprior").target.apply(lambda t: (t == pdir).mean())
        row["practice_fav_prior"], row["practice_fav_other"] = shown_practice.get(True), shown_practice.get(False)
    return row


def main(accuracy, root):
    warnings.filterwarnings("ignore")
    keep = set(catalog.load_trials(min_easy_accuracy=accuracy).subject_id)
    sessions = catalog.load_block_sessions()
    sessions = sessions[~sessions.session_id.str.endswith("_explicit") & sessions.subject_id.isin(keep)]
    practice = sessions[sessions.phase == "practice"]
    trials = sessions[(sessions.phase == "trial") & (sessions.is_valid == True) & (sessions.reaction_time >= main_config.BEHAVIOR.min_rt)]
    trials = trials[trials.prior.isin(SINGLE_PRIORS)]
    rows = []
    for sid, d in trials.groupby("session_id"):
        rows.append({"session_id": sid, "group": d.group.iloc[0], "site": d.site.iloc[0],
                     **session_checks(d, practice[practice.session_id == sid])})
    table = pd.DataFrame(rows)
    table["prior_use"] = np.select([(table.coef > 0) & (table.p < ALPHA), (table.coef < 0) & (table.p < ALPHA)], ["uses", "reversed"], "n.s.")
    catalog.save_table(table, "prior_use/reversal_checks.csv", root=root, index=False)

    pd.set_option("display.width", 250)
    print(pd.crosstab(table.group, table.prior_use))
    print("\nP(choose favoured) at 0% coherence by prior use (session means):")
    print(table.groupby("prior_use")[["p_fav_0_prior", "p_fav_0_equal"]].mean().round(3))
    reversed_ = table[table.prior_use == "reversed"]
    print(f"\nreversed sessions: presented split prior colour {reversed_.shown_fav_prior.min():.3f}-{reversed_.shown_fav_prior.max():.3f}, "
          f"equal colour {reversed_.shown_fav_equal.min():.3f}-{reversed_.shown_fav_equal.max():.3f}")
    show = ["session_id", "site", "prior", "p_fav_0_prior", "p_fav_0_equal", "fisher_p", "coef", "p", "coef_1st_half", "coef_2nd_half",
            *[c for c in table.columns if c.startswith("block")], "practice_fav_prior", "practice_fav_other"]
    print(reversed_[show].round(3).to_string(index=False))
    print("\nprior use by prior condition:")
    print(table.groupby("prior").agg(coef=("coef", "mean"), sem=("coef", "sem"), sessions=("coef", "size"),
                                     uses=("prior_use", lambda s: (s == "uses").sum()), reversed=("prior_use", lambda s: (s == "reversed").sum())).round(3))
    print("red -> right coefficient over sessions:", stats.ttest_1samp(table.red_right_coef, 0))
    acc = trials.groupby(["session_id", "coherence", "color", "target"]).outcome.mean().unstack(["color", "target"])
    print("\naccuracy by colour x target side (session means):")
    print(acc.groupby(level="coherence").mean().round(3))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--accuracy", type=float, default=0.75)
    parser.add_argument("--root", default="artifacts", choices=("artifacts", "outputs"))
    args = parser.parse_args()
    main(args.accuracy, args.root)
