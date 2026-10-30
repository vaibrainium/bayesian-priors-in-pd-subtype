"""Group psychometric curves per prior colour (healthy, PD OFF, PD ON) at several accuracy thresholds.

For each `min_easy_accuracy` in THRESHOLDS the trials are loaded with the usual load-time screens (config subject
lists, design screen, and the accuracy screen under the config's `easy_accuracy_rule`), and each group's curves are
drawn the way notebook 2.20 does (src/utils/group_psych): one psychometric function per subject (per session for
patients) and colour, averaged across subjects (mean +- SEM), fitted with logit_4. x = coherence signed toward the
prior's favoured side, y = P(choose the favoured side); "Positive Prior" is the colour carrying the prior, "Equal
Prior" the 50:50 colour.

Writes <root>/group_psychometrics/accuracy_thresholds.{png,pdf} and accuracy_thresholds.csv (one row per threshold x
group: subjects, trials, P(choose favoured) at 0% coherence per colour, prior effect).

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


def zero_coherence(data):
    """P(choose favoured) at 0% coherence per subject, for the prior colour (1) and the equal colour (0)."""
    zero = data[data.coherence == 0]
    return zero.groupby(["subject_id", "color"]).choice.mean().unstack()


def main(root):
    rows = []
    fig, axes = plt.subplots(len(THRESHOLDS), len(GROUPS), figsize=(13, 3.9 * len(THRESHOLDS)), sharex=True, sharey=True)
    for r, threshold in enumerate(THRESHOLDS):
        trials = catalog.load_trials(min_easy_accuracy=threshold)
        for c, (group, title, medication) in enumerate(GROUPS):
            ax, data = axes[r, c], group_trials(trials, group, medication)
            accum = new_accumulators()
            for _, subject in data.groupby("subject_id"):
                collect_psych(subject, accum)
            n = data.subject_id.nunique()
            if n:
                plot_mean_psych(ax, accum, POS_COLOR, EQ_COLOR, ERR_STYLE)
            zero = zero_coherence(data)
            effect = zero[1] - zero[0]
            p = stats.wilcoxon(effect).pvalue if len(effect) >= 6 else np.nan
            rows.append({"min_easy_accuracy": threshold, "group": title, "subjects": n, "trials": len(data),
                         "p_fav_0_positive": zero[1].mean(), "p_fav_0_equal": zero[0].mean(),
                         "prior_effect_mean": effect.mean(), "prior_effect_sem": effect.sem(), "prior_effect_wilcoxon_p": p,
                         "subject_ids": " ".join(sorted(data.subject_id.unique()))})
            ax.set_title(f"{title} | accuracy >= {threshold:.0%} | n = {n}", fontsize=10, loc="left")
            ax.text(0.97, 0.05, f"0% coh: prior {zero[1].mean():.2f}, equal {zero[0].mean():.2f}\n"
                                f"effect {effect.mean():+.3f} +- {effect.sem():.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8)
            ax.axhline(0.5, color="0.8", lw=0.8, zorder=0)
            ax.axvline(0, color="0.8", lw=0.8, zorder=0)
            ax.set_ylim(-0.02, 1.02)
            ax.spines[["top", "right"]].set_visible(False)
            if c == 0:
                ax.set_ylabel("P(choose favoured side)")
            if r == len(THRESHOLDS) - 1:
                ax.set_xlabel("coherence toward favoured side (%)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Group psychometric curves per prior colour by accuracy threshold (mean +- SEM across subjects)", x=0.01, ha="left")
    fig.tight_layout()
    catalog.save_figure(fig, "group_psychometrics/accuracy_thresholds", root=root)
    table = pd.DataFrame(rows)
    catalog.save_table(table, "group_psychometrics/accuracy_thresholds.csv", root=root, index=False)
    print(table.drop(columns="subject_ids").round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts", choices=("artifacts", "outputs"))
    main(parser.parse_args().root)
