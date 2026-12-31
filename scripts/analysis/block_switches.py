"""Describe posterior switches at block boundaries using saved M0 folds."""

from datetime import datetime, timezone
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ssm.messages import hmm_expected_states

from scripts.glm_hmm.joint_patient import RUN, cohort, unpack

JOINT = RUN / "joint-20261231T025738Z-583270"
WINDOW = 20


def switch_probabilities(sequence, weights, transition, initial):
    x, y, observed = sequence
    logits = x @ weights.T
    emissions = (y[:, None] * logits - np.logaddexp(0, logits)) * observed[:, None]
    transitions = np.repeat(transition[None, :, :], len(x) - 1, axis=0)
    _, joint, _ = hmm_expected_states(initial, transitions, emissions)
    np.testing.assert_allclose(joint.sum(axis=(1, 2)), 1)
    return joint[:, 0, 1] + joint[:, 1, 0]


def main():
    pairs, folds = cohort()
    trials = pd.read_parquet(RUN / "results/state_plots_2026-12-31_final/trials.parquet")
    holds = pd.read_csv(JOINT / "summary/held_out_posteriors.csv").query("model == 'M0'")
    holds = holds.set_index(["subject_id", "medication"], verify_integrity=True)
    fits = {f: unpack(np.array(json.loads((JOINT / f"{f}.json").read_text())["best"]["theta"]), "M0") for f in range(5)}
    windows, counts = [], []
    offsets = np.arange(-WINDOW, WINDOW + 1)
    for sid, visits in pairs.items():
        weights, transitions, initial = fits[folds[sid]]
        for m, med in enumerate(("off", "on")):
            session = trials.loc[trials.subject_id.eq(sid) & trials.medication.eq(med)].sort_values("trial")
            x, y, observed = visits[m]
            np.testing.assert_array_equal(session.observed, observed)
            np.testing.assert_array_equal(session.choice.to_numpy()[observed], y[observed])
            np.testing.assert_allclose(session.signed_coherence.to_numpy()[observed] / 100, x[observed, 0])
            if session.block.isna().any() or not session.trial.diff().dropna().eq(1).all():
                raise ValueError("Block metadata or trial sequence incomplete")
            switch = switch_probabilities(visits[m], weights[m], transitions[m], initial)
            np.testing.assert_allclose(switch.mean() * 100, holds.loc[(sid, med), "expected_switches_per_100"], atol=1e-9)
            block = session.block.to_numpy()
            boundaries = np.flatnonzero(block[1:] != block[:-1])
            included = 0
            for b in boundaries:
                start, end = b - WINDOW, b + WINDOW
                if start < 0 or end >= len(switch) or np.count_nonzero((boundaries >= start) & (boundaries <= end)) != 1:
                    continue
                included += 1
                for offset, prob in zip(offsets, switch[start : end + 1]):
                    windows.append((sid, med, session.trial.iloc[b + 1], offset, prob * 100))
            counts.append((sid, med, len(boundaries), included))

    events = pd.DataFrame(windows, columns=["subject_id", "medication", "boundary_trial", "offset", "switch_pct"])
    coverage = pd.DataFrame(counts, columns=["subject_id", "medication", "boundaries", "included"])
    patient = events.groupby(["subject_id", "medication", "offset"]).switch_pct.mean().unstack("offset")
    flank = patient.loc[:, abs(patient.columns) >= 10].mean(axis=1)
    contrast = pd.DataFrame({"boundary_pct": patient[0], "flank_pct": flank, "difference_pp": patient[0] - flank})
    rng = np.random.default_rng(20261231)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    rows = []
    for med, color in [("off", "#0072B2"), ("on", "#D55E00")]:
        a = patient.xs(med, level="medication").to_numpy()
        ix = rng.integers(len(a), size=(10000, len(a)))
        ci = np.percentile(a[ix].mean(axis=1), [2.5, 97.5], axis=0)
        ax.plot(offsets, a.mean(axis=0), label=f"{med.upper()} (n={len(a)})", color=color)
        ax.fill_between(offsets, *ci, color=color, alpha=0.16)
        c = contrast.xs(med, level="medication")
        d = c.difference_pp.to_numpy()
        lo, hi = np.percentile(d[ix].mean(axis=1), [2.5, 97.5])
        rows.append(dict(medication=med, patients=len(a), **c.mean().to_dict(), ci_low=lo, ci_high=hi, patients_higher=int((d > 0).sum())))
    ax.axvline(0, ls="--", lw=1, color="0.4")
    ax.set(xlabel="Trials from block boundary", ylabel="Posterior switch probability (%)")
    ax.legend(frameon=False)
    out = RUN / "results" / datetime.now(timezone.utc).strftime("block_switches_%Y%m%dT%H%M%S%fZ")
    out.mkdir()
    fig.savefig(out / "block_switches.png", dpi=180)
    events.to_csv(out / "boundary_windows.csv", index=False)
    coverage.to_csv(out / "coverage.csv", index=False)
    contrast.to_csv(out / "patient_contrasts.csv")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    print(out)
    print(coverage.groupby("medication")[["boundaries", "included"]].sum())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
