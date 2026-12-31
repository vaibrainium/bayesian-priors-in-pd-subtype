"""Descriptive paired decomposition for the visually selected patient cohort."""

from pathlib import Path

import numpy as np
import pandas as pd

root = Path("outputs/patient-group-glm-hmm/20261214T182519654892Z-fit/results")
plots = root / "state_plots_2026-12-31_final"
for med in ("off", "on"):
    scores = pd.read_csv(root / f"fits/{med}/held_out_sessions.csv")
    assert scores.groupby("session_id").test_trials.nunique().eq(1).all()
    scores["bits"] = scores.test_log_likelihood / scores.test_trials / np.log(2)
    table = scores.pivot(index="session_id", columns="states", values="bits")
    gain = table[2] - table[1]
    print(med, len(gain), (gain > 0).sum(), gain.mean(), gain.median())

weights = pd.read_csv(plots / "weights.csv")
occ = pd.read_csv(plots / "occupancy.csv")
keys = ["subject_id", "patient_group", "state"]
data = weights.query("feature == 'color'").merge(occ, on=keys + ["medication", "session_id"], validate="one_to_one").set_index(keys + ["medication"])
w = data.weight.unstack()
for metric in ["posterior_occupancy", "decoded_occupancy"]:
    p = data[metric].unstack()

    def per_patient(values):
        return values.groupby(level=[0, 1]).sum()

    np.testing.assert_allclose(per_patient(p), 1)
    changes = pd.DataFrame(
        {
            "total": per_patient(w.on * p.on - w.off * p.off),
            "weight": per_patient((w.on - w.off) * p.mean(axis=1)),
            "occupancy": per_patient((p.on - p.off) * w.mean(axis=1)),
        }
    )
    np.testing.assert_allclose(changes.total, changes.weight + changes.occupancy, atol=1e-12)
    print(metric, changes.mean(), (changes.weight.abs() > changes.occupancy.abs()).sum())
    print(changes.groupby(level=1).mean())
    print(changes.gt(0).groupby(level=1).sum())
    # Stress test the decomposition by reversing every ON state assignment.
    swapped = w.on.groupby(level=[0, 1]).transform(lambda x: x.iloc[::-1].to_numpy())
    swapped_p = p.on.groupby(level=[0, 1]).transform(lambda x: x.iloc[::-1].to_numpy())
    alt = per_patient((swapped - w.off) * (swapped_p + p.off) / 2)
    print("weight dominates under either pairing", ((alt.abs() > (changes.total - alt).abs()) & (changes.weight.abs() > changes.occupancy.abs())).sum())
