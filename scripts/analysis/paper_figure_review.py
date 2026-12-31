"""Build local manuscript figures and a self-contained HTML review."""

from base64 import b64encode
from datetime import datetime, timezone
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from ssm.messages import hmm_expected_states

from scripts.glm_hmm.joint_patient import RUN, cohort, unpack

JOINT = RUN / "joint-20261231T025738Z-583270/summary"
RESULTS = RUN / "results"
STATE = RESULTS / "state_plots_2026-12-31_final"
VISIT = RESULTS / "visit_static_20261231T032109832035Z"
MOTOR = RESULTS / "paired_motor_20261231T023651176339Z"
BLOCK = RESULTS / "block_switches_20261231T032807959337Z"
BLUE, ORANGE = "#0072B2", "#B84C17"


def panels(rows, cols, height):
    fig, axes = plt.subplots(rows, cols, figsize=(183 / 25.4, height / 25.4), layout="constrained")
    flat = np.atleast_1d(axes).ravel()
    for index, ax in enumerate(flat):
        ax.set_title(chr(97 + index), loc="left", weight="bold", fontsize=8)
    return fig, flat


def bootstrap(values):
    sample = np.asarray(values)
    ix = np.random.default_rng(20261231).integers(len(sample), size=(10000, len(sample)))
    return np.percentile(sample[ix].mean(axis=1), [2.5, 97.5], axis=0)


def points(ax, groups, labels, intervals=None):
    ax.axhline(0, color="0.65", lw=0.7)
    for j, group in enumerate(groups):
        arr = np.asarray(group)
        ax.scatter(j + np.linspace(-0.16, 0.16, len(arr)), arr, s=9, alpha=0.56, color=BLUE)
        if intervals is not None:
            ax.vlines(j, *intervals[j], color="black", lw=1.15)
        ax.scatter(j, arr.mean(), marker="D", color="black", s=15, zorder=4)
    ax.set_xticks(range(len(labels)), labels)


def paired(ax, frame, ylabel):
    ax.plot([0, 1], frame[["off", "on"]].to_numpy().T, "o-", color=BLUE, lw=0.6, ms=2, alpha=0.26)
    ax.plot([0, 1], frame[["off", "on"]].mean(), "D-", color="black", ms=4, lw=1)
    ax.set(xticks=[0, 1], xticklabels=["OFF", "ON"], ylabel=ylabel, xlim=(-0.35, 1.35))


def task_schematic(ax):
    ax.set_axis_off()
    ax.set(xlim=(0, 10), ylim=(0, 2.5))
    rng = np.random.default_rng(7)
    for i, label in enumerate(["Fixation", "Choice targets", "Glass pattern", "Response and\nfeedback"]):
        left = 0.1 + 2.5 * i
        ax.add_patch(plt.Rectangle((left, 0.8), 1.85, 1.25, color="#263238"))
        if i <= 1:
            ax.scatter(left + 0.925, 1.42, s=7, c="white")
        if i in (1, 2):
            ax.scatter([left + 0.32, left + 1.53], [1.42] * 2, s=6, c="white")
        if i == 2:
            dots = rng.uniform([left + 0.55, 1.07], [left + 1.21, 1.72], (43, 2))
            for shift in (0, 0.065):
                ax.scatter(dots[:, 0] + shift, dots[:, 1] + shift, s=2, color="#E7AF6C")
        if i == 3:
            ax.text(left + 0.925, 1.42, "←   →", color="white", ha="center", va="center")
        if i < 3:
            ax.annotate("", (left + 2.39, 1.42), (left + 1.92, 1.42), arrowprops={"arrowstyle": "->", "lw": 0.7})
        ax.text(left + 0.925, 0.64, label, ha="center", va="top", fontsize=6)


def m0_trace(ax, data, example):
    pairs, folds = cohort()
    shard = json.loads((JOINT.parent / f"{folds[example]}.json").read_text())
    weights, trans, pi = unpack(np.asarray(shard["best"]["theta"]), "M0")
    strong = np.argmax(weights[0, :, 0])
    for i, (med, color, ls) in enumerate([("off", BLUE, "--"), ("on", ORANGE, "-")]):
        x, y, mask = pairs[example][i]
        logits = x @ weights[i].T
        emission = (y[:, None] * logits - np.logaddexp(0, logits)) * mask[:, None]
        gamma, _, _ = hmm_expected_states(pi, trans[i : i + 1], emission)
        trace = data.loc[data.subject_id.eq(example) & data.medication.eq(med)].sort_values("trial")
        np.testing.assert_array_equal(trace.observed, mask)
        ax.plot(trace.trial, np.where(mask, gamma[:, strong], np.nan), ls, color=color, lw=0.8, label=med.upper())
    ax.set(xlabel="Original trial", ylabel="P(state 1 | choices)", ylim=(-0.05, 1.05))
    ax.legend(frameon=False)


def state_count_groups(out, save, group_names, group_labels):
    sessions = pd.read_csv(RUN / "preprocessed/sessions.csv")
    folds = pd.read_csv(RUN / "preprocessed/folds.csv").set_index("subject_id", verify_integrity=True).fold
    frames = []
    for med in ["off", "on"]:
        raw = pd.read_csv(RESULTS / f"fits/{med}/held_out_sessions.csv")
        data = raw.merge(sessions.query("medication == @med"), on="session_id", validate="m:1")
        assert len(data) == len(raw) == 156 and set(data.states) == set(range(1, 7))
        np.testing.assert_array_equal(data.fold, data.subject_id.map(folds))
        np.testing.assert_array_equal(data.test_trials, data.model_observed_choices)
        data["score"] = data.test_log_likelihood / data.test_trials / np.log(2)
        wide = data.pivot(index=["subject_id", "patient_group"], columns="states", values="score")
        assert wide.shape == (26, 6) and np.isfinite(wide.to_numpy()).all()
        frames.append(wide.assign(medication=med, gain_2_vs_1=wide[2] - wide[1], gain_3_vs_2=wide[3] - wide[2]).reset_index())
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(out / "state_count_patient_scores.csv", index=False)
    tidy = scores.melt(id_vars=["subject_id", "patient_group", "medication"], value_vars=["gain_2_vs_1", "gain_3_vs_2"], var_name="increment", value_name="gain")
    summary = tidy.groupby(["patient_group", "medication", "increment"]).gain.agg(patients="size", mean="mean", median="median", improved=lambda x: (x > 0).sum())
    summary.to_csv(out / "state_count_group_summary.csv")
    print(summary.round(5).to_string())
    gains = tidy.pivot(index=["subject_id", "patient_group", "increment"], columns="medication", values="gain")
    preferred = gains.reset_index().query("patient_group in ['OFF_GOOD_ON_BAD','OFF_BAD_ON_GOOD']").copy()
    preferred["difference"] = np.where(preferred.patient_group.eq("OFF_GOOD_ON_BAD"), preferred.off - preferred.on, preferred.on - preferred.off)
    contrast = preferred.groupby(["patient_group", "increment"]).difference.agg(patients="size", mean="mean", median="median", higher_in_better_condition=lambda x: (x > 0).sum())
    contrast.to_csv(out / "state_count_paired_summary.csv")
    print(contrast.round(5).to_string())
    fig, axes = panels(4, 2, 190)
    for j, (increment, title) in enumerate([("gain_2_vs_1", "2 vs 1"), ("gain_3_vs_2", "3 vs 2")]):
        bounds = tidy.loc[tidy.increment.eq(increment), "gain"] * 1000
        margin = (bounds.max() - bounds.min()) * 0.06
        for i, (group, label) in enumerate(zip(group_names, group_labels)):
            ax = axes[2 * i + j]
            values = gains.xs((group, increment), level=("patient_group", "increment")) * 1000
            paired(ax, values, "Gain (millibits per choice)")
            ax.axhline(0, color=".55", ls=":", lw=0.7)
            ax.set_ylim(bounds.min() - margin, bounds.max() + margin)
            ax.set_title(f"{label.replace(chr(10), ' ')} · {title}", loc="right", fontsize=6.8)
    save(
        fig,
        "ed4",
        "Do additional states help in the four behavioral groups?",
        "Each row is one behavioral group. Left, two versus one state. Right, three versus two states. Lines connect the same patient’s OFF and ON gains in held-out log likelihood. Black diamonds are means. Positive gains favor the larger model. The fits were trained on the pooled medication cohort with test patients withheld. The panels stratify predictive performance by visually assigned group. Column scales are shared. Group estimates are descriptive.",
    )
    return summary


def main():
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65, "pdf.fonttype": 42, "svg.fonttype": "none"})
    out = RESULTS / datetime.now(timezone.utc).strftime("paper_storyboard_%Y%m%dT%H%M%S%fZ")
    out.mkdir()
    entries = []

    def save(fig, key, title, caption):
        for suffix in ("pdf", "png"):
            fig.savefig(out / f"{key}.{suffix}", dpi=300)
        plt.close(fig)
        entries.append((key, title, caption))

    changes = pd.read_csv(MOTOR / "changes.csv")
    session = pd.read_csv(MOTOR / "sessions.csv")
    group_names = ["BOTH_BAD", "BOTH_GOOD", "OFF_GOOD_ON_BAD", "OFF_BAD_ON_GOOD"]
    group_labels = ["Both bad", "Both good", "OFF good /\nON bad", "OFF bad /\nON good"]
    psych = pd.read_csv(STATE / "psychometrics.csv")
    fig, axes = panels(3, 2, 160)
    task_schematic(axes[0])
    ax = axes[1]
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    for y, color, cue, meaning in [(0.73, ORANGE, "Prior cue", "One orientation is more frequent"), (0.33, BLUE, "Equal cue", "Both orientations are equally frequent")]:
        ax.scatter(0.10, y, s=35, color=color, marker="s" if cue == "Prior cue" else "o")
        ax.text(0.19, y + 0.05, cue, weight="bold", va="center")
        ax.text(0.19, y - 0.08, meaning, va="center")
    for med, ax in zip(("off", "on"), axes[2:4]):
        for c, color, marker, label in [(0, BLUE, "o", "Equal cue"), (1, ORANGE, "s", "Prior cue")]:
            stats = psych.loc[psych.medication.eq(med) & psych.color.eq(c)].groupby("signed_coherence").actual.agg(["mean", "sem"])
            ax.errorbar(stats.index, stats["mean"], stats["sem"], marker=marker, ms=3, color=color, label=label, lw=0.9)
        ax.set(xlabel="Signed orientation strength (% coherence)", ylabel="P(favored choice)", ylim=(-0.04, 1.04))
        ax.set_title(f"{med.upper()} (26 paired patients)", loc="right", fontsize=7)
        ax.legend(frameon=False)
    paired(axes[4], session.pivot(index="subject_id", columns="medication", values="zero_evidence_prior_effect") * 100, "Prior − equal choice (pp)")
    axes[5].set_axis_off()
    axes[5].text(0.05, 0.7, "The paired contrast", weight="bold", transform=axes[5].transAxes)
    axes[5].text(0.05, 0.57, "Zero orientation strength\nChoice history set to zero\nState probabilities from each visit", va="top", transform=axes[5].transAxes)
    save(
        fig,
        "fig1",
        "The colour cue and paired behavior",
        "<b>a</b>, Illustrative Glass-pattern trial schematic based on the earlier task deck. The schematic has no timing scale. <b>b</b>, Abstract cue meanings; the display colours here are plotting encodings. <b>c,d</b>, Observed OFF and ON psychometrics, mean across patients contributing to each bin ± s.e.m. <b>e,f</b>, Paired prior-minus-equal predicted choice probability from individual fits, evaluated at zero evidence and history and averaged using visit occupancy. Black diamonds show means.",
    )

    params = pd.read_csv(JOINT / "full_fit.csv").query("model=='M0' and medication=='off'")
    post = pd.read_csv(JOINT / "held_out_posteriors.csv").query("model=='M0'")
    trials = pd.read_parquet(STATE / "trials.parquet")
    fig, axes = panels(3, 2, 169)
    ax = axes[0]
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0.5, 0.91, "Evidence, cue, bias and choice history", ha="center")
    for xpos, c, lab in [(0.27, BLUE, "State 1"), (0.73, ORANGE, "State 2")]:
        ax.annotate(lab, (xpos, 0.47), ha="center", va="center", bbox={"boxstyle": "round,pad=.4", "fc": "white", "ec": c})
        ax.annotate("", (xpos, 0.57), (xpos, 0.80), arrowprops={"arrowstyle": "->", "color": c})
        ax.annotate("", (xpos, 0.36), (xpos, 0.18), arrowprops={"arrowstyle": "<-", "connectionstyle": "arc3,rad=.65", "color": c})
    for left, right, y in [(0.40, 0.60, 0.52), (0.60, 0.40, 0.42)]:
        ax.annotate("", (right, y), (left, y), arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.text(0.5, 0.06, "State-specific choice rules  →  Choice", ha="center")
    x = np.linspace(-1, 1, 160)
    for row, c, ax in zip(params.itertuples(), [BLUE, ORANGE], axes[1:3]):
        for prior, ls in [(0, "--"), (1, "-")]:
            ax.plot(x * 100, expit(row.bias + row.stimulus * x + row.color * prior), ls, color=c, label="Prior cue" if prior else "Equal cue")
        ax.set(xlabel="Signed orientation strength (% coherence)", ylabel="P(favored choice)", ylim=(0, 1))
        ax.set_title(f"State {row.state}", loc="right", fontsize=7)
        ax.legend(frameon=False, fontsize=6)
    feats = ["stimulus", "color", "bias", "prev_choice_1", "prev_target_1", "prev_choice_target_1"]
    for i, (row, c) in enumerate(zip(params.itertuples(), [BLUE, ORANGE])):
        axes[3].scatter([getattr(row, f) for f in feats], np.arange(6) + (0.15 if i else -0.15), s=16, color=c, marker="s" if i else "o", label=f"State {row.state}")
    axes[3].axvline(0, color="0.65", lw=0.6)
    axes[3].set(yticks=range(6), yticklabels=["Orientation", "Prior", "Bias", "Prev. choice", "Prev. target", "Choice × target"], xlabel="Choice weight (log odds)")
    axes[3].invert_yaxis()
    axes[3].legend(frameon=False)
    paired(axes[4], post.pivot(index="subject_id", columns="medication", values="state1_occupancy") * 100, "State 1 occupancy (%)")
    axes[4].set_ylim(-4, 104)
    m0_trace(axes[5], trials, "P18")
    save(
        fig,
        "fig2",
        "Two choice strategies and their dynamics",
        "<b>a</b>, Two-state choice model. The two arrows between states represent cross-state transitions; each state can also persist. <b>b–d</b>, Full-cohort M0 psychometrics at zero history and choice weights. State 1 has higher orientation sensitivity. <b>e</b>, Held-out M0 state 1 posterior occupancy across observed choices. <b>f</b>, Held-out M0 posterior trace for the example retained from notebook 4.30, P18. Gaps mark masked choices. The trace illustrates one patient.",
    )

    scores = pd.read_csv(VISIT / "scores.csv").set_index("subject_id")
    comp = pd.read_csv(JOINT / "comparison.csv", index_col="model")
    models = ["M1", "M2", "M3", "M4"]
    fig, axes = panels(2, 2, 138)
    ax = axes[0]
    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.text(0.58, 0.94, "OFF", ha="center", weight="bold")
    ax.text(0.86, 0.94, "ON", ha="center", weight="bold")
    for y, lab, states in [(0.72, "Fixed per patient", [0] * 8), (0.46, "Fixed per visit", [0] * 4 + [1] * 4), (0.20, "Switching within visit", [0, 0, 1, 1, 1, 0, 0, 1])]:
        ax.text(0.02, y, lab, va="center", fontsize=6.7)
        for j, state in enumerate(states):
            ax.add_patch(plt.Rectangle((0.46 + 0.062 * j + (0.032 if j >= 4 else 0), y - 0.047), 0.055, 0.094, color=[BLUE, ORANGE][state]))
    diff = scores[["stable", "M0"]].sub(scores.visit_static, axis=0) * 1000
    points(axes[1], [diff[m] for m in diff], ["Fixed per\npatient", "Switching\n(M0)"], [bootstrap(diff[m]) for m in diff])
    axes[1].set_ylabel("Gain over fixed per visit\n(millibits per choice)")
    ax = axes[2]
    ax.set_axis_off()
    table = ax.table(
        cellText=[["M0", "Shared", "Shared"], ["M1", "Separate", "Shared"], ["M2", "Shared", "Separate"], ["M3", "Separate", "Separate"], ["M4", "Prior only", "Shared"]],
        colLabels=["Model", "Choice weights", "Transitions"],
        cellLoc="center",
        bbox=[0.02, 0.08, 0.96, 0.81],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d9dfe0")
        if row == 0:
            cell.set_facecolor("#edf4f5")
            cell.set_text_props(weight="bold")
    gain = scores[models].sub(scores.M0, axis=0) * 1000
    points(axes[3], [gain[m] for m in models], models, comp.loc[models, ["ci_low", "ci_high"]].to_numpy() * 1000)
    axes[3].set_ylabel("Gain over M0 (millibits per choice)")
    save(
        fig,
        "fig3",
        "What improves held-out prediction?",
        "<b>a</b>, Illustrative state sequences under each baseline. <b>b</b>, Prediction relative to one independently drawn, fixed latent class per visit. <b>c</b>, Parameters allowed to differ with medication. <b>d</b>, Prediction relative to M0. Dots are patient-level gains, diamonds are means and bars are conditional 95% patient-bootstrap intervals. Both visits are held out together. M0 gained 4.7 millibits per choice over the fixed-per-visit baseline.",
    )

    fig, axes = panels(3, 2, 170)
    prior = session.pivot(index="subject_id", columns="medication", values="zero_evidence_prior_effect") * 100
    low, high = prior.min().min(), prior.max().max()
    pad = (high - low) * 0.08
    grouped = changes.set_index("subject_id").join((scores.M4 - scores.M0).mul(1000).rename("prior_model_gain"), validate="1:1")
    np.testing.assert_allclose(grouped.weighted_color, grouped.color_weight_term + grouped.color_occupancy_term, atol=1e-9)
    group_tables = [grouped.loc[grouped.patient_group.eq(g)] for g in group_names]
    for ax, label, rows in zip(axes[:4], group_labels, group_tables):
        paired(ax, prior.loc[rows.index], "Prior − equal choice (pp)")
        ax.set_ylim(low - pad, high + pad)
        ax.axhline(0, ls=":", color=".6", lw=0.6)
        ax.set_title(f"{label.replace(chr(10), ' ')} (n={len(rows)})", loc="right", fontsize=7)
    switching = group_tables[2:]
    ax = axes[4]
    ax.axhline(0, lw=0.7, color=".6")
    for i, (feature, color, label) in enumerate(
        [
            ("color_weight_term", BLUE, "Within-state weight"),
            ("color_occupancy_term", ORANGE, "Occupancy"),
        ]
    ):
        for j, rows in enumerate(switching):
            pos = j + (-0.16 if i == 0 else 0.16)
            ax.scatter(pos + np.linspace(-0.09, 0.09, len(rows)), rows[feature], color=color, alpha=0.5, s=10)
            ax.scatter(pos, rows[feature].mean(), marker="D", color=color, s=16, label=label if j == 0 else None)
    ax.set(xticks=[0, 1], xticklabels=group_labels[2:], ylabel="Prior weight contribution\n(ON − OFF, log odds)")
    ax.legend(frameon=False, fontsize=6)
    points(axes[5], [rows.prior_model_gain for rows in group_tables], group_labels)
    axes[5].set_ylabel("M4 gain over M0\n(millibits per choice)")
    save(
        fig,
        "fig4",
        "Behavioral groups show different paired patterns",
        "<b>a–d</b>, Individual paired changes in prior-minus-equal choice probability at zero orientation strength and zero history, using the occupancy-weighted predictions of each visit fit. All panels share a scale. <b>e</b>, Symmetric decomposition of the change in the occupancy-weighted prior coefficient for the two groups that changed direction. The contributions sum to the total coefficient change and depend on how the separately fitted states are matched. <b>f</b>, Patient-held-out gain for the prior-only medication model (M4) relative to M0. Diamonds denote means. The groups were visually defined using related task behavior, so both comparisons are exploratory.",
    )
    metrics = ["zero_evidence_prior_effect", "weighted_color", "color_weight_term", "color_occupancy_term", "prior_model_gain"]
    table = grouped.groupby("patient_group")[metrics].mean().reindex(group_names)
    table["zero_evidence_prior_effect"] *= 100
    table.insert(0, "patients", [len(rows) for rows in group_tables])
    table.index = [s.replace(chr(10), " ") for s in group_labels]
    table.columns = ["Patients", "Choice difference change (pp)", "Prior weight change", "Weight contribution", "Occupancy contribution", "M4 gain (millibits per choice)"]
    table.to_csv(out / "behavioral_groups.csv")
    print(table.round(3).to_string())

    fig, axes = panels(1, 2, 76)
    stats = pd.read_csv(MOTOR / "exploratory.csv").set_index("endpoint").loc["weighted_color"]
    types = ["tremor", "bradykinetic"]
    points(axes[0], [changes.loc[changes.trem_vs_brady_type.eq(t), "weighted_color"] for t in types], ["TD (7)", "BD (7)"])
    axes[0].set_ylabel("Prior weight change (ON − OFF)")
    counts = changes.trem_vs_brady_type.value_counts().reindex(["tremor", "bradykinetic", "intermediate", "missing"])
    axes[1].barh(["Tremor-dominant", "Bradykinesia-dominant", "Intermediate", "Missing"], counts, color=BLUE)
    axes[1].set_xlabel("Patients")
    save(
        fig,
        "ed1",
        "Motor phenotype contrasts and label coverage",
        f"<b>a</b>, Occupancy-weighted prior changes for patients with either dominant motor label. TD minus BD is {stats.td_minus_bd:.3f} (95% bootstrap interval {stats.ci_low:.3f} to {stats.ci_high:.3f}; Holm-adjusted P = {stats.p_holm:.2f} across seven endpoints). <b>b</b>, Motor label coverage for all 26 patients. Label availability varies by site.",
    )

    fig, axes = panels(1, 2, 76)
    w = pd.read_csv(BLOCK / "boundary_windows.csv")
    profile = w.groupby(["subject_id", "medication", "offset"]).switch_pct.mean().unstack()
    for med, c in [("off", BLUE), ("on", ORANGE)]:
        v = profile.xs(med, level="medication")
        ci = bootstrap(v)
        axes[0].plot(v.columns, v.mean(), color=c, label=med.upper(), ls="--" if med == "off" else "-")
        axes[0].fill_between(v.columns, *ci, color=c, alpha=0.15)
    axes[0].axvline(0, color="0.5", ls=":", lw=0.8)
    axes[0].set(xlabel="Trials from boundary", ylabel="Posterior switch probability (%)")
    axes[0].legend(frameon=False)
    d = pd.read_csv(BLOCK / "patient_contrasts.csv").pivot(index="subject_id", columns="medication", values="difference_pp")
    paired(axes[1], d, "Boundary minus flanks (pp)")
    axes[1].axhline(0, color=".6", lw=0.7)
    save(
        fig,
        "ed2",
        "Switch posteriors around recording-block boundaries",
        "<b>a</b>, Mean event-aligned posterior switch probability and pointwise 95% patient-bootstrap bands from held-out M0. <b>b</b>, Paired patient contrasts at trial zero versus flanks (offsets −20 to −10 and +10 to +20). All 86 events retain the recorded prior and task phase. The same 15 Harvard and Stanford patients contribute across conditions. The paired ON-minus-OFF interval spans zero.",
    )

    fig, axes = panels(1, 2, 76)
    for med, c in [("off", BLUE), ("on", ORANGE)]:
        t = pd.read_csv(RESULTS / f"fits/{med}/held_out_sessions.csv")
        t["score"] = t.test_log_likelihood / t.test_trials / np.log(2)
        p = t.pivot(index="session_id", columns="states", values="score")
        g = p.sub(p[1], axis=0)
        axes[0].errorbar(g.columns, g.mean(), g.sem(), marker="o", ms=3, label=med.upper(), color=c)
    axes[0].set(xlabel="Number of states", ylabel="Gain over one state (bits per choice)")
    axes[0].legend(frameon=False)
    diag = pd.read_csv(JOINT / "diagnostics.csv")
    for j, (model, g) in enumerate(diag.groupby("model", sort=False)):
        axes[1].scatter(g.fold, g.converged + (j - 2.5) * 0.075, s=11, label=model)
    axes[1].set(xlabel="Fold (5 = all patients)", ylabel="Converged starts", yticks=[18, 19, 20], ylim=(17.8, 20.7), xticks=range(6))
    axes[1].legend(frameon=False, ncol=2, loc="lower left")
    save(
        fig,
        "ed3",
        "State-count selection and optimization checks",
        "<b>a</b>, Separate OFF and ON patient-held-out grid scores relative to one state, mean ± s.e.m. The original one-s.e.m. rule selected two states in both conditions. <b>b</b>, All 20 starts converged for each model and fold. Vertical offsets separate overlapping markers. No retained solution hit the bound flag.",
    )

    state_summary = state_count_groups(out, save, group_names, group_labels)
    write_html(out, entries, table, state_summary)
    print(out)


def write_html(out, entries, group_table, state_summary):
    intro = """<p class="eyebrow">Manuscript planning · Nature Human Behaviour Article</p>
<h1>Latent decision strategies across medication states in Parkinson’s disease</h1>
<p class="lead">A shared two-state model predicted choices better than a strategy fixed within each visit. Adding medication-specific weights or transitions gave no overall predictive gain in this cohort.</p>
<nav><a href="#outline">Paper outline</a> <a href="#fig1">Main figures</a> <a href="#fig4">Behavioral groups</a> <a href="#ed1">Extended Data</a> <a href="#ed4">State counts by group</a> <a href="#submission">Submission checks</a></nav>
<section id="outline"><h2>Paper outline</h2>
<dl><dt>Introduction</dt><dd>Explain how sensory evidence and learned priors shape decisions. Ask whether strategy changes within a visit and whether medication condition improves the prediction of how choices or transitions vary.</dd>
<dt>Results 1 · Paired behavior</dt><dd>Describe the task, paired visits, cohort selection and behavioral variability (Fig. 1). Open with the task rule and the meaning of the two colours. Establish the four visual groups as exploratory.</dd>
<dt>Results 2 · Latent states</dt><dd>Explain the two fitted choice rules and their occupancy (Fig. 2). Put the state-count grid and convergence checks in Extended Data Fig. 3.</dd>
<dt>Results 3 · Competing explanations</dt><dd>Compare medication-specific models and the fixed-per-visit baseline using held-out predictions (Fig. 3). Lead with the shared model’s gain of 0.0047 bits per choice over the visit baseline. Treat medication differences in prior use as uncertain.</dd>
<dt>Results 4 · Heterogeneity across behavioral groups</dt><dd>Show the paired results for all four visually defined groups (Fig. 4). Ask whether weight and occupancy changes differ in the two groups with opposing behavioral patterns. Treat group-level prediction gains as exploratory.</dd>
<dt>Discussion</dt><dd>Explain that prediction supports within-visit dynamics, while individual state sequences remain model-based estimates. Discuss visual selection, the modest effects, long fitted state durations and the need for independent replication. Use Mohammadi et al. as context for possible trial-level drivers of switching.</dd>
<dt>Methods</dt><dd>Document site recruitment, task protocol, medication timing and visit order, visual cohort selection, exclusions and masking, model parameter constraints, held-out folds, convergence and conditional patient bootstrap. Describe the baseline and exploratory analyses as follow-ups.</dd></dl></section>"""
    sections = []
    for key, title, caption in entries:
        label = f"Figure {key[-1]}" if key.startswith("fig") else f"Extended Data Figure {key[-1]}"
        data = b64encode((out / f"{key}.png").read_bytes()).decode()
        sections.append(f"""<section id="{key}"><p class="eyebrow">{label}</p><h2>{title}</h2>
<figure><img alt="{title}. Panel details follow in the caption." src="data:image/png;base64,{data}">
<figcaption>{caption}</figcaption></figure><a href="{key}.pdf" download>Download vector PDF</a></section>""")
        if key == "fig4":
            summary = group_table.to_html(float_format=lambda x: f"{x:.3f}", border=0)
            sections[-1] = sections[-1].replace("</section>", f"<h3>Group averages</h3><div class='table-wrap'>{summary}</div></section>")
        if key == "ed4":
            table = state_summary.reset_index()
            table["patient_group"] = table.patient_group.str.replace("_", " ").str.capitalize()
            table["increment"] = table.increment.map({"gain_2_vs_1": "2 vs 1", "gain_3_vs_2": "3 vs 2"})
            table[["mean", "median"]] *= 1000
            table.columns = ["Behavioral group", "Condition", "States", "Patients", "Mean gain (millibits)", "Median gain (millibits)", "Patients gaining"]
            html_table = table.to_html(index=False, float_format=lambda x: f"{x:.2f}", border=0)
            sections[-1] = sections[-1].replace("</section>", f"<h3>Held-out gains by group and condition</h3><div class='table-wrap'>{html_table}</div></section>")
    tail = """<section id="submission"><h2>Before submission</h2><ul>
<li>Confirm task instructions, medication schedules, study dates, ethics and recruitment denominators against the source records. Verify the schematic against site protocols, including actual cue assignments and timing.</li>
<li>Report cohort selection and its limitations. Separate model selection, follow-up model comparisons and exploratory patient phenotypes.</li>
<li>Prepare panel-linked source tables, legends, reporting summary and data/code availability statements under the study’s sharing terms.</li>
<li>The PDF drafts use a 183 mm review width, panel letters, sans-serif labels, editable text and comparable axis scales. Verify final sizing and Extended Data formats against the journal’s production instructions.</li>
</ul><p><a href="https://www.nature.com/nathumbehav/submission-guidelines/preparing-your-submission">Nature Human Behaviour submission guidance</a> · <a href="https://www.nature.com/nathumbehav/submission-guidelines/aip-and-formatting">Formatting guidance</a> · <a href="https://research-figure-guide.nature.com/">Nature research figure guide</a></p>
<p>Generated by scripts/analysis/paper_figure_review.py from the saved patient-group results, joint comparison, visit-level baseline, motor analysis and block-boundary tables. Captions identify summaries that come from separate individual fits.</p></section>"""
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Manuscript figure review</title>
<style>
:root{color:#202a2f;background:#f2f1ec;font:16px/1.6 system-ui,sans-serif}body{margin:0}main{max-width:1000px;margin:auto;padding:clamp(16px,4vw,52px)}header{padding:24px 0}h1,h2{font-family:Georgia,serif;line-height:1.14}h1{font-size:clamp(32px,5vw,58px);max-width:800px;margin:.3em 0}h2{font-size:clamp(24px,3vw,34px);margin:.3em 0 .65em}.lead{font-size:1.18rem;max-width:730px}.eyebrow{font-size:.76rem;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:#8e412a}nav{display:flex;flex-wrap:wrap;gap:16px;padding:14px 0}a{color:#155468;text-underline-offset:4px}section{background:white;margin:22px 0;padding:clamp(18px,4vw,40px);border:1px solid #dddcd4}dt{font-weight:bold;margin-top:14px}dd{margin:2px 0 0}figure{margin:0 0 16px}img{display:block;width:100%;height:auto;margin:8px 0 16px}figcaption{font-size:.92rem;line-height:1.6}li{margin:.45em 0}.table-wrap{overflow-x:auto}table{border-collapse:collapse;font-size:.85rem}th,td{padding:.45rem;text-align:right;border-bottom:1px solid #dddcd4}th:first-child{text-align:left}@media print{section{break-inside:avoid}}
</style><main>"""
    (out / "paper_review.html").write_text(page + intro + "".join(sections) + tail + "</main></html>")


if __name__ == "__main__":
    main()
