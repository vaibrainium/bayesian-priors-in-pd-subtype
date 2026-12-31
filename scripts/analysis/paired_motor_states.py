"""Paired summaries and exploratory TD minus BD contrasts from saved individual models."""

import argparse
from itertools import combinations
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.analysis.plot_patient_group_glm_hmm import RUN, load_analysis
from src.data_io.paths import writable

ENDPOINTS = ["weighted_color", "weighted_stimulus", "state1_occupancy", "switches_per_100", "color_weight_term", "color_occupancy_term", "zero_evidence_prior_effect"]


def measures(session):
    w = session["weights"]
    p = session["occupancy"]
    features = session["features"]
    t = session["trials"]
    states = t.decoded_state.to_numpy()
    change = states[1:] != states[:-1]
    starts = np.r_[0, np.flatnonzero(change) + 1]
    runs = np.diff(np.r_[starts, len(states)])
    b = w[:, features.index("bias")]
    color = w[:, features.index("color")]
    result = dict(state1_occupancy=p[0], switches_per_100=100 * change.mean(), zero_evidence_prior_effect=p @ (expit(b + color) - expit(b)), min_occupancy=p.min())
    for k in range(2):
        lengths = runs[states[starts] == k + 1]
        result[f"state{k + 1}_mean_run"] = lengths.mean() if len(lengths) else np.nan
        result[f"state{k + 1}_prior_effect"] = expit(b[k] + color[k]) - expit(b[k])
    for j, name in enumerate(features):
        result["weighted_" + name] = p @ w[:, j]
        for k in range(2):
            result[f"state{k + 1}_{name}"] = w[k, j]
    return result


def paired(analysis, labels):
    values = {s["session_id"]: measures(s) for s in analysis["sessions"].values()}
    meta = analysis["manifest"][["session_id", "subject_id", "patient_group", "site", "medication"]]
    frame = meta.join(pd.DataFrame(values).T, on="session_id", validate="1:1")
    keys = ["subject_id", "patient_group", "site"]
    label = "trem_vs_brady_type"
    frame = frame.merge(labels[keys + [label]], on=keys, validate="m:1", how="left")
    if len(frame) != 52 or frame[label].isna().any():
        raise ValueError("Missing patient metadata")
    keys = keys + [label]
    off, on = [frame[frame.medication == med].set_index(keys, verify_integrity=True).drop(columns=["session_id", "medication"]).sort_index() for med in ("off", "on")]
    pd.testing.assert_index_equal(off.index, on.index)
    delta = on - off
    p = (off.state1_occupancy + on.state1_occupancy) / 2
    delta["color_weight_term"] = p * delta.state1_color + (1 - p) * delta.state2_color
    delta["color_occupancy_term"] = delta.state1_occupancy * (off.state1_color + on.state1_color - off.state2_color - on.state2_color) / 2
    np.testing.assert_allclose(delta.weighted_color, delta.color_weight_term + delta.color_occupancy_term, atol=1e-10)
    delta["min_occupancy_across_sessions"] = np.minimum(off.min_occupancy, on.min_occupancy)
    return frame, delta.reset_index()


def contrasts(delta):
    groups = [delta.loc[delta.trem_vs_brady_type == name, ENDPOINTS].to_numpy() for name in ("tremor", "bradykinetic")]
    if [len(x) for x in groups] != [7, 7] or not np.isfinite(np.vstack(groups)).all():
        raise ValueError("Expected seven complete patients per dominant subtype")
    rng = np.random.default_rng(20261231)
    td, bd = groups
    effect = td.mean(0) - bd.mean(0)
    boot = td[rng.integers(7, size=(10000, 7))].mean(1) - bd[rng.integers(7, size=(10000, 7))].mean(1)
    pooled = np.vstack(groups)
    allocation = np.array(list(combinations(range(14), 7)))
    null = 2 * (pooled[allocation].mean(1) - pooled.mean(0))
    raw = (abs(null) >= abs(effect) - 1e-12).mean(0)
    idx = raw.argsort()
    adj = np.empty_like(raw)
    adj[idx] = np.minimum(1, np.maximum.accumulate(raw[idx] * np.arange(len(idx), 0, -1)))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(endpoint=ENDPOINTS, td_change=td.mean(0), bd_change=bd.mean(0), td_minus_bd=effect, ci_low=lo, ci_high=hi, p_exact=raw, p_holm=adj))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    labels = pd.read_csv(RUN / "results/motor_labels_2026-12-31.csv")
    frame, delta = paired(load_analysis(), labels)
    stats = contrasts(delta)
    out = RUN / "results" / datetime.now(timezone.utc).strftime("paired_motor_%Y%m%dT%H%M%S%fZ")
    writable(out / "sessions.csv")
    frame.to_csv(out / "sessions.csv", index=False, mode="x")
    delta.to_csv(out / "changes.csv", index=False, mode="x")
    stats.to_csv(out / "exploratory.csv", index=False, mode="x")
    for key in ["patient_group", "trem_vs_brady_type"]:
        delta.groupby(key)[ENDPOINTS].agg(["count", "mean", "median", "std"]).to_csv(out / f"{key}.csv", mode="x")
    print(out)
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
