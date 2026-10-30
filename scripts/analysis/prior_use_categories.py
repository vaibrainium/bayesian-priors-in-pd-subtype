"""Which patients use the prior OFF and ON medication, at several accuracy thresholds.

For each PD session (processed valid trials: choice 1 = favoured side, color 1 = prior colour) a logistic regression
choice ~ signed_coherence + color is fitted. The `color` coefficient is the prior colour's shift toward the favoured
side over the equal colour, in log-odds; a session "uses the prior" when it is positive with Wald p < 0.05 (two-sided,
uncorrected, one test per session). A significant negative coefficient is listed as `reversed` and counts as no use.

Each patient passing the load-time screens at a threshold (accuracy on valid 100%-coherence trials, config
`easy_accuracy_rule`) falls in one category: both, only OFF, only ON, neither.

Writes <root>/prior_use/categories.csv (one row per threshold x patient: coefficient, p and P(choose favoured) at 0%
coherence per colour, for OFF and ON, and the category) and prints the counts and subjects per category.

    .venv/bin/python -m scripts.analysis.prior_use_categories [--root artifacts|outputs]
"""

import argparse

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.data_io import catalog

THRESHOLDS = (0.75, 0.80, 0.90)
ALPHA = 0.05
CATEGORIES = ("both", "only OFF", "only ON", "neither")


def prior_use(session):
    """Coefficient and p of the prior colour in choice ~ signed_coherence + color, and P(favoured) at 0% per colour."""
    fit = smf.logit("choice ~ signed_coherence + color", data=session.astype({"choice": float, "color": float})).fit(disp=0)
    zero = session[session.coherence == 0].groupby("color").choice.mean()
    return {"coef": fit.params["color"], "p": fit.pvalues["color"], "p_fav_0_prior": zero.get(1, np.nan), "p_fav_0_equal": zero.get(0, np.nan)}


def category(off, on):
    return CATEGORIES[[off and on, off and not on, on and not off, not (off or on)].index(True)]


def main(root):
    rows = []
    for threshold in THRESHOLDS:
        trials = catalog.load_trials(min_easy_accuracy=threshold)
        site = catalog.load_metadata(stages=(), min_easy_accuracy=threshold).drop_duplicates("subject_id").set_index("subject_id").experiment_site
        for subject, data in trials[trials.group == "pd"].groupby("subject_id"):
            row = {"min_easy_accuracy": threshold, "subject_id": subject, "site": site.get(subject)}
            for medication, session in data.groupby("medication"):
                for key, value in prior_use(session).items():
                    row[f"{medication}_{key}"] = value
            uses = {m: row[f"{m}_coef"] > 0 and row[f"{m}_p"] < ALPHA for m in ("off", "on")}
            row["reversed"] = " ".join(m.upper() for m in ("off", "on") if row[f"{m}_coef"] < 0 and row[f"{m}_p"] < ALPHA)
            row["category"] = category(uses["off"], uses["on"])
            rows.append(row)
    table = pd.DataFrame(rows)
    catalog.save_table(table, "prior_use/categories.csv", root=root, index=False)
    for threshold, block in table.groupby("min_easy_accuracy"):
        print(f"\naccuracy >= {threshold:.0%}: {len(block)} patients")
        for name in CATEGORIES:
            members = block[block.category == name]
            print(f"  {name:9s} {len(members):2d}  {' '.join(members.subject_id)}")
        if block.reversed.str.len().any():
            print("  reversed (significant shift away from the favoured side):", ", ".join(f"{r.subject_id} {r.reversed}" for r in block[block.reversed != ""].itertuples()))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts", choices=("artifacts", "outputs"))
    main(parser.parse_args().root)
