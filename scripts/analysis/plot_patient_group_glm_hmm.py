"""Inspect individual patient GLM-HMM fits using the plotting approach of notebook 4.10."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from scipy.special import expit

from src.data_io import catalog
from src.data_io.paths import OUTPUTS
from src.shared_glm_hmm.selection import _align_perm


RUN = OUTPUTS / "patient-group-glm-hmm/20261214T182519654892Z-fit"
GROUP_LABELS = {
    "BOTH_BAD": "Both bad",
    "BOTH_GOOD": "Both good",
    "OFF_GOOD_ON_BAD": "OFF good / ON bad",
    "OFF_BAD_ON_GOOD": "OFF bad / ON good",
}
STATE_COLORS = ("#0072B2", "#D55E00")
COLOR_STYLES = ((0, "Equal colour", "--", "#6B7280"), (1, "Prior colour", "-", "#171717"))
FEATURE_LABELS = {
    "stimulus": "Motion\nevidence",
    "color": "Prior\ncolour",
    "bias": "Bias",
    "prev_choice_1": "Previous\nchoice",
    "prev_target_1": "Previous\ntarget",
    "prev_choice_target_1": "Previous\nchoice × target",
}
PLOT_STYLE = {
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 15,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
}


def load_analysis(run=RUN):
    """Decode each individual fit and align its weights and states to the pooled references."""
    manifest = catalog.read(run / "preprocessed/sessions.csv")
    raw = catalog.read(run / "preprocessed/all_trials.parquet")
    bundles = {med: catalog.read(run / "results/fits" / med / "model_final.pkl") for med in ("off", "on")}
    features = bundles["off"]["config"]["model_features"]
    if bundles["on"]["config"]["model_features"] != features:
        raise ValueError("OFF and ON feature definitions differ")
    if any(bundle["best_k"] != 2 for bundle in bundles.values()):
        raise ValueError("These views require the verified two-state OFF and ON fits")
    reference = -bundles["off"]["model"]["pooled"].observations.params[:, 0, :]
    reference = reference[np.argsort(-reference[:, features.index("stimulus")])]
    sessions, trial_frames, weight_rows, occupancy_rows, alignment_rows = {}, [], [], [], []

    for med, bundle in bundles.items():
        pooled_weights = -bundle["model"]["pooled"].observations.params[:, 0, :]
        pooled_order = _align_perm(pooled_weights, reference)
        pooled_reference = pooled_weights[pooled_order]
        expected = set(manifest.loc[manifest.medication.eq(med), "session_id"])
        if set(bundle["data"]) != expected or set(bundle["model"]["models"]) != expected:
            raise ValueError(f"{med.upper()} models do not cover the staged cohort")
        for sid, model in bundle["model"]["models"].items():
            frame = bundle["data"][sid]
            x = frame[features].to_numpy(dtype=float)
            y = frame.choices.to_numpy(dtype=int).reshape(-1, 1)
            mask = frame["mask"].to_numpy(dtype=bool)
            weights = -model.observations.params[:, 0, :]
            order = _align_perm(weights, pooled_reference)
            aligned_weights = weights[order]
            posterior = model.expected_states(y, input=x, mask=mask[:, None])[0][:, order]
            inverse = np.argsort(order)
            states = inverse[model.most_likely_states(y, input=x, mask=mask[:, None])]
            predicted = (expit(x @ aligned_weights.T) * posterior).sum(axis=1)
            metadata = manifest.set_index("session_id").loc[sid]
            original = raw[raw.session_id.eq(sid)].reset_index(drop=True)
            valid_before = np.flatnonzero(original.outcome.notna())
            first = valid_before[bundle["config"]["n_trials_back"] - 1] + 1
            original = original.iloc[first:].reset_index(drop=True)
            if len(original) != len(frame):
                raise ValueError(f"Trial positions differ for {sid}")
            np.testing.assert_array_equal(mask, original.choice.notna())
            np.testing.assert_allclose(x[mask, features.index("stimulus")], original.loc[mask, "signed_coherence"] / 100)
            np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-7)
            occupancy = posterior[mask].mean(axis=0)
            np.testing.assert_allclose(occupancy.sum(), 1, atol=1e-7)
            common = {"session_id": sid, "subject_id": metadata.subject_id, "medication": med, "patient_group": metadata.patient_group}
            trials = pd.DataFrame(
                {
                    **common,
                    "trial": first + np.arange(len(frame)) + 1,
                    "block": original.block.to_numpy(),
                    "observed": mask,
                    "signed_coherence": original.signed_coherence.to_numpy(),
                    "color": original.color.to_numpy(),
                    "choice": original.choice.to_numpy(),
                    "predicted_choice_probability": predicted,
                    "decoded_state": states + 1,
                    "p_state_1": posterior[:, 0],
                    "p_state_2": posterior[:, 1],
                }
            )
            sessions[sid] = {**common, "weights": aligned_weights, "occupancy": occupancy, "trials": trials, "features": features}
            trial_frames.append(trials)
            for state in range(2):
                occupancy_rows.append(
                    {
                        **common,
                        "state": state + 1,
                        "posterior_occupancy": occupancy[state],
                        "decoded_occupancy": np.mean(states[mask] == state),
                        "observed_trials": int(mask.sum()),
                        "decoded_visits": int((states[0] == state) + np.count_nonzero((states[1:] == state) & (states[:-1] != state))),
                    }
                )
                alignment_rows.append(
                    {**common, "state": state + 1, "original_state": int(order[state]) + 1, "pooled_original_state": int(pooled_order[state]) + 1, "weight_distance_to_pooled": float(np.linalg.norm(aligned_weights[state] - pooled_reference[state]))}
                )
                weight_rows.extend({**common, "state": state + 1, "feature": feature, "weight": value} for feature, value in zip(features, aligned_weights[state], strict=True))
    return {"run": run, "manifest": manifest, "sessions": sessions, "trials": pd.concat(trial_frames, ignore_index=True), "weights": pd.DataFrame(weight_rows), "occupancy": pd.DataFrame(occupancy_rows), "alignment": pd.DataFrame(alignment_rows)}


def select_sessions(analysis, medication=None, group=None, subject=None):
    """Return sessions in staged patient order for the selected view."""
    return [session for session in analysis["sessions"].values() if (medication is None or session["medication"] == medication) and (group is None or session["patient_group"] == group) and (subject is None or session["subject_id"] == subject)]


def psychometric_table(analysis):
    """One observed/model mean per patient, colour and presented coherence."""
    valid = analysis["trials"].query("observed")
    return valid.groupby(["subject_id", "session_id", "patient_group", "medication", "color", "signed_coherence"]).agg(actual=("choice", "mean"), predicted=("predicted_choice_probability", "mean"), trials=("choice", "size")).reset_index()


def mean_sem(values):
    values = np.asarray(values)
    sem = values.std(axis=0, ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.zeros_like(values[0])
    return values.mean(axis=0), sem


def plot_psychometric(ax, sessions):
    data = pd.concat([s["trials"] for s in sessions], ignore_index=True).query("observed")
    data = data.groupby(["subject_id", "color", "signed_coherence"])[["choice", "predicted_choice_probability"]].mean().reset_index()
    for color, label, style, ink in COLOR_STYLES:
        selected = data[data.color.eq(color)]
        means = selected.groupby("signed_coherence")[["choice", "predicted_choice_probability"]].mean()
        sem = selected.groupby("signed_coherence").choice.sem().fillna(0)
        ax.errorbar(means.index, means.choice, yerr=sem, color=ink, marker="o" if color else "s", ms=4, linestyle="none", capsize=2, label=label)
        ax.plot(means.index, means.predicted_choice_probability, color=ink, ls=style, lw=1.8)
    ax.set(title="Behavior + fitted GLM-HMM")
    ax.legend(fontsize=7, frameon=False, loc="upper left")


def plot_state_curve(ax, sessions, state):
    features = sessions[0]["features"]
    weights = np.stack([session["weights"][state] for session in sessions])
    mean_weights = weights.mean(axis=0)
    grid = np.linspace(-1, 1, 201)
    for color, _, style, _ in COLOR_STYLES:
        design = np.zeros((len(grid), len(features)))
        design[:, features.index("stimulus")] = grid
        design[:, features.index("bias")] = 1
        design[:, features.index("color")] = color
        ax.plot(grid * 100, expit(design @ weights.T), color=STATE_COLORS[state], ls=style, alpha=0.16, lw=0.65)
        ax.plot(grid * 100, expit(design @ mean_weights), color=STATE_COLORS[state], ls=style, lw=2.1)
    ax.set(title=f"State {state + 1} choice function")


def plot_weights(ax, sessions):
    weights = np.stack([s["weights"] for s in sessions])
    means, sem = mean_sem(weights)
    x = np.arange(weights.shape[2])
    for state, color in enumerate(STATE_COLORS):
        ax.plot(x, weights[:, state].T, color=color, alpha=0.16, lw=0.6)
        ax.errorbar(x, means[state], yerr=sem[state], color=color, marker="o", ms=3.5, capsize=2, lw=1.5, label=f"State {state + 1}")
    ax.axhline(0, color=".7", lw=0.65)
    ax.set_xticks(x, [FEATURE_LABELS[feature] for feature in sessions[0]["features"]], rotation=38, ha="right", fontsize=7)
    ax.set(title="State weights", ylabel="GLM weight (log-odds)")
    ax.legend(fontsize=7, frameon=False)


def plot_occupancy(ax, sessions):
    occupancy = np.stack([s["occupancy"] for s in sessions])
    means, sem = mean_sem(occupancy)
    for patient in occupancy:
        ax.plot([0, 1], patient, color=".7", lw=0.7, alpha=0.5)
    for state, color in enumerate(STATE_COLORS):
        jitter = np.linspace(-0.09, 0.09, len(sessions))
        ax.scatter(state + jitter, occupancy[:, state], color=color, s=13, alpha=0.55)
        ax.errorbar(state, means[state], yerr=sem[state], marker="D", color="black", ms=4, capsize=3, zorder=4)
    ax.set(title="Time in each state", ylabel="Mean posterior probability", xticks=[0, 1], xticklabels=["State 1", "State 2"], ylim=(-0.03, 1.03))


@plt.rc_context(PLOT_STYLE)
def plot_overview(analysis, medication=None, group=None, subject=None):
    """Behavior, the two state functions, weights and occupancy, following notebook 4.10."""
    medications = [medication] if medication else ["off", "on"]
    fig, axes = plt.subplots(len(medications), 5, figsize=(20, 4.3 * len(medications)), squeeze=False, layout="constrained")
    title = subject or GROUP_LABELS.get(group, "All selected patients")
    fig.suptitle(title, fontsize=16, y=0.995)
    weight_min = analysis["weights"].weight.min()
    weight_max = analysis["weights"].weight.max()
    padding = 0.06 * (weight_max - weight_min)
    for row, med in enumerate(medications):
        sessions = select_sessions(analysis, medication=med, group=group, subject=subject)
        if not sessions:
            raise ValueError(f"Empty view for {title}, {med}")
        ax = axes[row]
        plot_psychometric(ax[0], sessions)
        for state in range(2):
            plot_state_curve(ax[state + 1], sessions, state)
        for panel in ax[:3]:
            panel.set(xlim=(-105, 105), ylim=(-0.04, 1.04), xlabel="Coherence toward favoured side (%)")
            panel.axhline(0.5, color=".8", lw=0.6)
        ax[0].set_ylabel(f"{med.upper()} · n = {len(sessions)}\nP(choose favoured side)")
        for panel in ax[1:3]:
            panel.set_ylabel("P(choose favoured side)")
        plot_weights(ax[3], sessions)
        ax[3].set_ylim(weight_min - padding, weight_max + padding)
        plot_occupancy(ax[4], sessions)
    fig.get_layout_engine().set(rect=(0, 0.075, 1, 0.85))
    fig.text(
        0.015,
        0.018,
        "Individual session fits aligned to pooled references. Thin lines show patients; points/error bars show mean ± SEM across patients.\n"
        "Solid = prior colour; dashed = equal colour. State curves use mean weights with history predictors set to 0. Occupancy uses observed-choice trials.",
        fontsize=9,
    )
    return fig


@plt.rc_context(PLOT_STYLE)
def plot_state_sequences(analysis, medication=None, group=None, subject=None):
    """Draw every patient's decoded trial segments on the original main-task trial axis."""
    medications = [medication] if medication else ["off", "on"]
    selections = [select_sessions(analysis, med, group, subject) for med in medications]
    fig, axes = plt.subplots(1, len(medications), figsize=(15, max(3.4, 0.24 * max(map(len, selections)) + 1.8)), squeeze=False, layout="constrained")
    cmap = ListedColormap(["#D1D5DB", *STATE_COLORS])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    for ax, med, sessions in zip(axes[0], medications, selections, strict=True):
        longest = max(s["trials"].trial.max() for s in sessions)
        raster = np.full((len(sessions), longest), np.nan)
        labels = []
        for row, session in enumerate(sessions):
            trials = session["trials"]
            raster[row, trials.trial.to_numpy() - 1] = np.where(trials.observed, trials.decoded_state, 0)
            labels.append(session["subject_id"])
        ax.imshow(raster, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest", origin="upper", extent=(0.5, longest + 0.5, len(sessions) - 0.5, -0.5))
        ax.set(yticks=np.arange(len(sessions)), yticklabels=labels, xlabel="Main-task trial", title=med.upper())
        ax.tick_params(axis="y", labelsize=8)
        for row in range(1, len(sessions)):
            if sessions[row]["patient_group"] != sessions[row - 1]["patient_group"]:
                ax.axhline(row - 0.5, color="white", lw=2)
    handles = [Line2D([0], [0], color=color, lw=5, label=label) for color, label in [(STATE_COLORS[0], "State 1"), (STATE_COLORS[1], "State 2"), ("#D1D5DB", "Masked choice")]]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"{subject or GROUP_LABELS.get(group, 'All selected patients')} · trial segments", fontsize=14)
    return fig


@plt.rc_context(PLOT_STYLE)
def plot_session(analysis, subject):
    """Inspect posterior uncertainty, decoded segments and predicted choices for one patient."""
    fig, axes = plt.subplots(4, 1, figsize=(15, 8), layout="constrained")
    for row, med in enumerate(("off", "on")):
        session = select_sessions(analysis, med, subject=subject)[0]
        trials = session["trials"]
        ax = axes[2 * row]
        for state, color in enumerate(STATE_COLORS, 1):
            ax.plot(trials.trial, trials[f"p_state_{state}"], color=color, lw=1, label=f"State {state}")
        ax.set(title=f"{subject} {med.upper()} · posterior state probability", ylabel="Probability", ylim=(-0.04, 1.04))
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        ax = axes[2 * row + 1]
        ax.plot(trials.trial, trials.predicted_choice_probability, color="black", lw=0.65, label="Fitted P(choose favoured)")
        for state, color in enumerate(STATE_COLORS, 1):
            selected = trials[trials.observed & trials.decoded_state.eq(state)]
            ax.scatter(selected.trial, selected.choice, s=5, color=color, alpha=0.45)
        for block_start in trials.loc[trials.block.ne(trials.block.shift()), "trial"].iloc[1:]:
            axes[2 * row].axvline(block_start, color=".65", ls=":", lw=0.6)
            ax.axvline(block_start, color=".65", ls=":", lw=0.6)
        ax.set(ylabel="Favoured choice", xlabel="Main-task trial", ylim=(-0.08, 1.08))
        ax.legend(loc="upper right", fontsize=8)
    return fig


def export_analysis(analysis, destination):
    """Write a complete descriptive figure set and its source tables to a fresh folder."""
    destination.mkdir(parents=True, exist_ok=False)
    figures = {}
    views = [("off", {"medication": "off"}), ("on", {"medication": "on"})]
    views += [(group.lower(), {"group": group}) for group in GROUP_LABELS]
    for name, selection in views:
        for suffix, plotter in (("overview", plot_overview), ("segments", plot_state_sequences)):
            fig = plotter(analysis, **selection)
            stem = f"{name}_{suffix}"
            for extension in ("png", "pdf"):
                fig.savefig(destination / f"{stem}.{extension}", dpi=160)
            plt.close(fig)
            figures[stem] = f"{stem}.png"
    for name in ("weights", "occupancy", "alignment"):
        catalog.write(analysis[name], destination / f"{name}.csv", index=False)
    catalog.write(psychometric_table(analysis), destination / "psychometrics.csv", index=False)
    catalog.write(analysis["trials"], destination / "trials.parquet", index=False)
    summary = analysis["occupancy"].groupby(["patient_group", "medication", "state"]).posterior_occupancy.agg(["size", "mean", "sem"]).reset_index()
    catalog.write(summary, destination / "group_occupancy.csv", index=False)
    group_weights = analysis["weights"].groupby(["patient_group", "medication", "state", "feature"]).weight.agg(["size", "mean", "sem"]).reset_index()
    catalog.write(group_weights, destination / "group_weights.csv", index=False)
    provenance = {
        "run": str(analysis["run"]),
        "model_sha256": {med: hashlib.sha256((analysis["run"] / "results/fits" / med / "model_final.pkl").read_bytes()).hexdigest() for med in ("off", "on")},
        "state_alignment": "Individual weights matched to medication pooled reference using notebook 4.10 Hungarian weight distance. ON pooled reference matched to OFF reference. OFF reference sorted by decreasing stimulus weight.",
        "occupancy_denominator": "Observed-choice trials remaining after original GLM-HMM history warmup.",
        "curves": "State functions hold history inputs at zero and use mean aligned patient weights. Behavior and predicted choice bins are averaged within patient, then across patients.",
        "figures": figures,
    }
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir or args.run / "results" / f"state_plots_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
    with plt.rc_context({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
        export_analysis(load_analysis(args.run), destination)
    print(f"Saved state plots to {destination}")


if __name__ == "__main__":
    main()
