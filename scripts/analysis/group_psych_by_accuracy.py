"""Group psychometric curves per prior colour (healthy, PD OFF, PD ON) at several accuracy thresholds.

For each `min_easy_accuracy` in THRESHOLDS the trials are loaded with the usual load-time screens (config subject
lists, design screen, and the accuracy screen under the config's `easy_accuracy_rule`), and each group's curves are
drawn the way notebook 2.20 does (src/utils/group_psych): one psychometric function per subject (per session for
patients) and colour, averaged across subjects (mean +- SEM), fitted with logit_4. x = coherence signed toward the
prior's favoured side, y = P(choose the favoured side); "Positive Prior" is the colour carrying the prior, "Equal
Prior" the 50:50 colour.

The fitted parameters of the two colours are compared within subject, as in 0.40: alpha = the logistic's `mean`
(horizontal shift, % coherence) and beta = its `var` (slope). Wilcoxon signed-rank (prior colour vs equal colour),
median difference and matched-pairs rank-biserial r; p values Holm-corrected over the 6 tests of each threshold
(3 groups x alpha, beta). Panels note each comparison; * marks corrected p < 0.05.

Writes <root>/group_psychometrics/accuracy_thresholds.{png,pdf} and accuracy_thresholds.csv (one row per threshold x
group: subjects, trials, P(choose favoured) at 0% coherence per colour, prior effect, alpha/beta tests), plus
accuracy_thresholds_by_site.csv with the same quantities per threshold x group x site and the subjects in each cell
(uncorrected p values; most site cells are too small for the tests, which need at least 6 subjects).

    .venv/bin/python -m scripts.analysis.group_psych_by_accuracy [--root artifacts|outputs]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.data_io import catalog
from src.utils.group_psych import collect_psych, new_accumulators, plot_mean_psych

THRESHOLDS = (0.60, 0.75, 0.80, 0.90)
GROUPS = (("healthy", "Healthy", None), ("pd_off", "PD OFF", "off"), ("pd_on", "PD ON", "on"))
POS_COLOR, EQ_COLOR = "#C2B39F", "#8C5A96"  # notebook 2.20
ERR_STYLE = {"elinewidth": 1.5, "capsize": 4, "capthick": 1.5}


def group_trials(trials, group, medication):
    if group == "healthy":
        return trials[trials.group == "hc"]
    return trials[(trials.group == "pd") & (trials.medication == medication)]


def paired_test(prior, equal):
    """Wilcoxon signed-rank of prior - equal, its median, and the matched-pairs rank-biserial r."""
    d = np.asarray(prior) - np.asarray(equal)
    d = d[~np.isnan(d) & (d != 0)]
    if len(d) < 6:
        return np.nan, np.nan, np.nan
    ranks = stats.rankdata(np.abs(d))
    r = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
    return np.median(d), r, stats.wilcoxon(d).pvalue


def holm(pvalues):
    """Holm-adjusted p values (NaN left as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    adjusted = np.full(len(p), np.nan)
    m, running = ok.sum(), 0.0
    values = p[ok]
    out = np.empty(m)
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * values[i]))
        out[i] = running
    adjusted[ok] = out
    return adjusted


def zero_coherence(data):
    """P(choose favoured) at 0% coherence per subject, for the prior colour (1) and the equal colour (0)."""
    zero = data[data.coherence == 0]
    return zero.groupby(["subject_id", "color"]).choice.mean().unstack()


def group_row(data):
    """Subjects, trials, P(choose favoured) at 0% coherence and the alpha / beta paired tests for one set of trials."""
    accum = new_accumulators()
    for _, subject in data.groupby("subject_id"):
        collect_psych(subject, accum)
    zero = zero_coherence(data)
    effect = zero[1] - zero[0]
    p = stats.wilcoxon(effect).pvalue if len(effect) >= 6 else np.nan
    row = {"subjects": data.subject_id.nunique(), "trials": len(data),
           "p_fav_0_positive": zero[1].mean(), "p_fav_0_equal": zero[0].mean(),
           "prior_effect_mean": effect.mean(), "prior_effect_sem": effect.sem(), "prior_effect_wilcoxon_p": p}
    for param, key in (("alpha", "mean"), ("beta", "var")):
        prior = [m.coefs_[key] for m in accum["pos"]["model"]]
        equal = [m.coefs_[key] for m in accum["eq"]["model"]]
        row[f"{param}_prior_median"], row[f"{param}_equal_median"] = np.median(prior), np.median(equal)
        row[f"{param}_diff_median"], row[f"{param}_r"], row[f"{param}_p"] = paired_test(prior, equal)
    row["subject_ids"] = " ".join(sorted(data.subject_id.unique()))
    return row, accum


def main(root):
    site = catalog.load_metadata(stages=(), min_easy_accuracy=None, prior_design_tolerance=None, subject_lists=None).drop_duplicates("subject_id").set_index("subject_id").experiment_site.str.replace("_", " ")
    rows, site_rows = [], []
    fig, axes = plt.subplots(len(THRESHOLDS), len(GROUPS), figsize=(13, 3.9 * len(THRESHOLDS)), sharex=True, sharey=True)
    for r, threshold in enumerate(THRESHOLDS):
        trials = catalog.load_trials(min_easy_accuracy=threshold)
        first_row = len(rows)
        for c, (group, title, medication) in enumerate(GROUPS):
            ax, data = axes[r, c], group_trials(trials, group, medication)
            row, accum = group_row(data)
            n = row["subjects"]
            if n:
                plot_mean_psych(ax, accum, POS_COLOR, EQ_COLOR, ERR_STYLE)
            rows.append({"min_easy_accuracy": threshold, "group": title, **row})
            per_site = data.assign(site=data.subject_id.map(site)).groupby("site")
            for name, site_data in per_site:
                site_rows.append({"min_easy_accuracy": threshold, "group": title, "site": name, **group_row(site_data)[0]})
            counts = ", ".join(f"{name} {d.subject_id.nunique()}" for name, d in per_site)
            ax.set_title(f"{title} | accuracy >= {threshold:.0%} | n = {n}\n{counts}", fontsize=9, loc="left")

            ax.axhline(0.5, color="0.8", lw=0.8, zorder=0)
            ax.axvline(0, color="0.8", lw=0.8, zorder=0)
            ax.set_ylim(-0.02, 1.02)
            ax.spines[["top", "right"]].set_visible(False)
            if c == 0:
                ax.set_ylabel("P(choose favoured side)")
            if r == len(THRESHOLDS) - 1:
                ax.set_xlabel("coherence toward favoured side (%)")
        # Holm over this threshold's 6 alpha / beta tests, then note them on the panels
        block = rows[first_row:]
        adjusted = holm([row[f"{param}_p"] for row in block for param in ("alpha", "beta")])
        for k, row in enumerate(block):
            row["alpha_p_holm"], row["beta_p_holm"] = adjusted[2 * k], adjusted[2 * k + 1]
            lines = [f"0% coh: prior {row['p_fav_0_positive']:.2f}, equal {row['p_fav_0_equal']:.2f}"]
            for param, symbol in (("alpha", "\u03b1"), ("beta", "\u03b2")):
                star = " *" if row[f"{param}_p_holm"] < 0.05 else ""
                lines.append(f"{symbol} prior-equal {row[f'{param}_diff_median']:+.3g}, r {row[f'{param}_r']:+.2f}, p_holm {row[f'{param}_p_holm']:.3f}{star}")
            ax = axes[r, k]
            ax.text(0.97, 0.04, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                    fontweight="bold" if "*" in "".join(lines) else "normal")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group psychometric curves per prior colour by accuracy threshold (mean +- SEM across subjects)", x=0.01, ha="left")
    fig.tight_layout()
    catalog.save_figure(fig, "group_psychometrics/accuracy_thresholds", root=root)
    table = pd.DataFrame(rows)
    catalog.save_table(table, "group_psychometrics/accuracy_thresholds.csv", root=root, index=False)
    show = ["min_easy_accuracy", "group", "subjects", "alpha_prior_median", "alpha_equal_median", "alpha_r", "alpha_p", "alpha_p_holm",
            "beta_prior_median", "beta_equal_median", "beta_r", "beta_p", "beta_p_holm"]
    print(table[show].round(3).to_string(index=False))
    by_site = pd.DataFrame(site_rows)
    catalog.save_table(by_site, "group_psychometrics/accuracy_thresholds_by_site.csv", root=root, index=False)
    return table, by_site


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts", choices=("artifacts", "outputs"))
    main(parser.parse_args().root)
