"""Compare M0 with a two-class mixture that draws a separate class per visit."""

from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from scripts.glm_hmm.joint_patient import RUN, STARTS, cohort, fit, objective


def main():
    pairs, folds = cohort()
    original = RUN / "joint-20261231T025738Z-583270/summary/patient_scores.csv"
    scores = pd.read_csv(original).set_index("subject_id", verify_integrity=True)
    assert set(scores.index) == set(pairs)
    fits = {}
    for fold in sorted(folds.unique()):
        # The existing stable model marginalizes one class per sequence group.
        # Singleton groups integrate OFF and ON independently.
        train = [[visit] for sid, pair in pairs.items() if folds[sid] != fold for visit in pair]
        starts = [fit("stable", train, 20261231 + j, 1500) for j in range(STARTS)]
        best = max((r for r in starts if r["success"]), key=lambda r: r["ll"])
        fits[int(fold)] = dict(best=best, starts=starts)
        theta = np.asarray(best["theta"])
        for sid in folds.index[folds == fold]:
            pair = pairs[sid]
            ll = -objective(theta, "stable", [[visit] for visit in pair])[0]
            scores.loc[sid, "visit_static"] = ll / (np.log(2) * sum(mask.sum() for _, _, mask in pair))
        print(f"Fold {fold}: {sum(r['success'] for r in starts)}/{STARTS} converged", flush=True)

    assert np.isfinite(scores.to_numpy()).all()
    delta = scores[["M0", "stable"]].sub(scores.visit_static, axis=0)
    rng = np.random.default_rng(20261231)
    boot = delta.to_numpy()[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975], axis=0)
    summary = pd.DataFrame(dict(gain_over_visit_static=delta.mean(), ci_low=low, ci_high=high, patients_better=(delta > 0).sum()))
    out = RUN / "results" / datetime.now(timezone.utc).strftime("visit_static_%Y%m%dT%H%M%S%fZ")
    out.mkdir()
    scores.to_csv(out / "scores.csv")
    summary.to_csv(out / "comparison.csv")
    (out / "fits.json").write_text(json.dumps(fits, allow_nan=False, indent=2))
    print(out)
    print(summary.to_string())


if __name__ == "__main__":
    main()
