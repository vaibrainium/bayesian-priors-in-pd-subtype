"""Verify the returned patient GLM-HMM fits and save descriptive session-model summaries.

Run with .venv/bin/python -m scripts.analysis.review_patient_group_glm_hmm.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from src.data_io import catalog
from src.glm_hmm.cv_utils import select_best_n_states
from src.shared_glm_hmm.fitting import session_arrays

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()

root = Path("outputs/patient-group-glm-hmm/20261214T182519654892Z-fit")
manifest = pd.read_csv(root / "preprocessed/sessions.csv")
folds = pd.read_csv(root / "preprocessed/folds.csv").set_index("subject_id").fold
rows = []
for med in ("off", "on"):
    d = root / "results/fits" / med
    b = catalog.read(d / "model_final.pkl")
    final = b["model"]
    expected = set(manifest.loc[manifest.medication.eq(med), "session_id"])
    assert set(b["data"]) == set(final["models"]) == expected
    obs, inp, mask = session_arrays(b)
    assert all(np.isfinite(x).all() for x in inp)
    pooled = final["pooled"]
    traces = final["fit_lls"]
    for sid, y, x, m in zip(b["data"], obs, inp, mask, strict=True):
        sm = final["models"][sid]
        assert sm.K == b["best_k"] and np.isfinite(traces[sid]).all()
        assert abs(traces[sid][-1] - traces[sid][-2]) < 1e-4 and len(traces[sid]) - 1 < 2500
        stored = pd.read_csv(d / "session_training.csv").set_index("session_id").loc[sid, "train_log_likelihood"]
        np.testing.assert_allclose(sm.log_likelihood(y, inputs=x, masks=m), stored, rtol=1e-8)
        for kind, model in [("pooled", pooled), ("individual", sm)]:
            weights = -model.observations.params[:, 0, :]
            gamma = model.expected_states(y, input=x, mask=m)[0]
            np.testing.assert_allclose(gamma.sum(axis=1), 1, atol=1e-7)
            occ = gamma[m[:, 0]].mean(axis=0)
            strong = int(weights[:, 0].argmax())
            z = model.most_likely_states(y, input=x, mask=m)
            switches = int(np.count_nonzero(np.diff(z)))
            rows.append(
                {
                    "session_id": sid,
                    "subject_id": sid.rsplit("_", 1)[0],
                    "medication": med,
                    "model": kind,
                    "strong_evidence_occupancy": occ[strong],
                    "weighted_color": occ @ weights[:, 1],
                    "weighted_stimulus": occ @ weights[:, 0],
                    "decoded_switches": switches,
                    "decoded_dwell": len(z) / (switches + 1),
                }
            )
    scores = pd.read_csv(d / "held_out_sessions.csv")
    assert len(scores) == 6 * 26 and not scores.duplicated(["states", "session_id"]).any()
    assert set(scores.session_id) == expected and scores.fold.eq(scores.session_id.map(manifest.set_index("session_id").subject_id).map(folds)).all()
    assert np.isfinite(scores.test_log_likelihood).all()
    table = scores.groupby(["states", "fold"])[["test_log_likelihood", "test_trials"]].sum().unstack()
    selection = select_best_n_states({"state_range": np.arange(1, 7), "test_ll": table.test_log_likelihood.to_numpy(), "n_test_trials": table.test_trials.to_numpy()}, b["data"])
    recorded = json.loads((d / "state_selection.json").read_text())
    assert selection["best"] == recorded["best"] == b["best_k"]
    np.testing.assert_allclose(selection["mean_bits"], recorded["mean_bits"])
    print(med, "K", b["best_k"], "one-state gain", selection["mean_bits"][1] - selection["mean_bits"][0])
    print("max fold iterations", pd.concat([pd.read_csv(p) for p in d.glob("fold_*_training.csv")]).em_iterations.max())
    print("expected dwell", 1 / (1 - np.diag(pooled.transitions.transition_matrix)))
summary = pd.DataFrame(rows).merge(manifest[["session_id", "patient_group"]], on="session_id", validate="many_to_one")
for kind, block in summary.groupby("model"):
    print(kind, block.groupby("medication")[["strong_evidence_occupancy", "weighted_color", "weighted_stimulus", "decoded_switches", "decoded_dwell"]].mean())
    print("zero-switch", block.groupby("medication").decoded_switches.apply(lambda s: int(s.eq(0).sum())))
    wide = block.pivot(index=["subject_id", "patient_group"], columns="medication", values=["weighted_color", "strong_evidence_occupancy", "weighted_stimulus"])
    diff = wide.xs("on", axis=1, level=1) - wide.xs("off", axis=1, level=1)
    print("changes", diff.groupby("patient_group").agg(["size", "mean", "median"]).to_string())
    if kind == "pooled":
        saved = pd.read_csv(root / "results/summaries/sessions.csv").set_index("session_id")
        np.testing.assert_allclose(block.set_index("session_id").weighted_color.sort_index(), saved.occupancy_weighted_color_log_odds.sort_index())

review = args.output_dir or root / "results/review_2026-12-30"
review.mkdir(exist_ok=False)
catalog.write(summary, review / "session_measures.csv", index=False)
individual = summary[summary.model.eq("individual")]
wide = individual.pivot(index=["subject_id", "patient_group"], columns="medication", values=["weighted_color", "strong_evidence_occupancy", "weighted_stimulus"])
changes = wide.xs("on", axis=1, level=1) - wide.xs("off", axis=1, level=1)
catalog.write(changes.add_suffix("_on_minus_off").reset_index(), review / "individual_paired_changes.csv", index=False)
group = changes.groupby("patient_group").agg(["count", "mean", "median"])
group.columns = ["_".join(c) for c in group.columns]
catalog.write(group.reset_index(), review / "individual_group_changes.csv", index=False)
print("VERIFIED all saved model likelihoods, convergence tolerances, state-count selections, and paired cohort coverage")
print("Saved descriptive review tables to", review)
