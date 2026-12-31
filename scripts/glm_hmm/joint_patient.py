"""Two-state paired GLM-HMMs. Fit marginal likelihood with exact score gradients."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from ssm.messages import hmm_expected_states

from src.data_io import catalog
from src.data_io.paths import OUTPUTS, writable

RUN = OUTPUTS / "patient-group-glm-hmm/20261214T182519654892Z-fit"
MODELS = ("M0", "M1", "M2", "M3", "M4", "stable")
FEATURES = ["stimulus", "color", "bias", "prev_choice_1", "prev_target_1", "prev_choice_target_1"]
FOLDS = 5
STARTS = 20


def cohort():
    folds = pd.read_csv(RUN / "preprocessed/folds.csv").set_index("subject_id", verify_integrity=True).fold
    manifest = pd.read_csv(RUN / "preprocessed/sessions.csv")
    if len(folds) != 26 or set(folds) != set(range(FOLDS)) or len(manifest) != 52:
        raise ValueError("Expected original paired cohort and five folds")
    pairs = {sid: [] for sid in folds.index}
    for med in ("off", "on"):
        bundle = catalog.read(RUN / "results/fits" / med / "model_final.pkl")
        if list(bundle["config"]["model_features"]) != FEATURES:
            raise ValueError("Unexpected design matrix")
        ids = manifest[manifest.medication == med].set_index("subject_id", verify_integrity=True).session_id
        if set(ids.index) != set(pairs) or set(ids) != set(bundle["data"]):
            raise ValueError("Incomplete paired design")
        for sid in pairs:
            data = bundle["data"][ids[sid]]
            x = np.ascontiguousarray(data[FEATURES], dtype=float)
            mask = data["mask"].to_numpy(bool)
            y = data.choices.to_numpy(float)
            if not np.isfinite(x).all() or not mask.any() or not np.isin(y[mask], [0, 1]).all():
                raise ValueError("Invalid sequence")
            # Masked rows advance time with neutral log emission.
            pairs[sid].append((x, np.where(mask, y, 0), mask))
    return pairs, folds


def layout(model):
    # Equal indices tie coefficients exactly. All models share the initial distribution.
    w = np.tile(np.arange(12).reshape(2, 6), (2, 1, 1))
    if model in ("M1", "M3"):
        w[1] += 12
    if model == "M4":
        w[1, :, 1] = [12, 13]
    a = w.max() + 1 + np.array([[0, 1], [0, 1]])
    if model in ("M2", "M3"):
        a[1] += 2
    return w, a, int((w.max() if model == "stable" else a.max()) + 1)


def unpack(theta, model):
    wi, ai, i = layout(model)
    pi = np.array([expit(theta[i]), expit(-theta[i])])
    trans = None if model == "stable" else np.stack([expit(theta[ai]), expit(-theta[ai])], axis=-1)
    return theta[wi], trans, pi


def objective(theta, model, pairs, decoded=None):
    wi, ai, i = layout(model)
    weights, trans, pi = unpack(theta, model)
    grad = np.zeros_like(theta)
    ll = 0.0
    for pair in pairs:
        emissions = []
        for m, (x, y, mask) in enumerate(pair):
            z = x @ weights[m].T
            emissions.append((y[:, None] * z - np.logaddexp(0, z)) * mask[:, None])
        if trans is None:
            # Integrate a single latent class over BOTH sessions, including held-out pairs.
            joint = np.log(pi) + sum(e.sum(axis=0) for e in emissions)
            norm = logsumexp(joint)
            ll += norm
            prob = np.exp(joint - norm)
            grad[i] += prob[0] - pi[0]
        for m, (x, y, mask) in enumerate(pair):
            if trans is None:
                gamma = prob[None, :]
            else:
                gamma, counts, norm = hmm_expected_states(pi, trans[m : m + 1], emissions[m])
                ll += norm
                grad[i] += gamma[0, 0] - pi[0]
                grad[ai[m]] += counts[0, :, 0] - counts[0].sum(axis=1) * trans[m, :, 0]
            if decoded is not None:
                order = np.argsort(-weights[0, :, 0])
                occupancy = gamma.mean(axis=0) if trans is None else gamma[mask].mean(axis=0)
                decoded.append(
                    dict(
                        medication=("off", "on")[m],
                        state1_occupancy=occupancy[order[0]],
                        weighted_color=occupancy @ weights[m, :, 1],
                        weighted_stimulus=occupancy @ weights[m, :, 0],
                        expected_switches_per_100=0.0 if trans is None else 100 * (counts[0, 0, 1] + counts[0, 1, 0]) / (len(mask) - 1),
                    )
                )
            residual = (y[:, None] - expit(x @ weights[m].T)) * mask[:, None]
            grad[wi[m]] += (gamma * residual).T @ x
    return -float(ll), -grad


def fit(model, pairs, seed, limit):
    wi, ai, i = layout(model)
    rng = np.random.default_rng(seed)
    start = rng.normal(0, 0.35, i + 1)
    for m in range(2):
        start[wi[m, :, 0]] = rng.uniform([2, 0.2], [6, 2])
        if model != "stable":
            start[ai[m]] = [1, -1] * rng.uniform(1, 6, 2)
    result = minimize(objective, start, args=(model, pairs), method="L-BFGS-B", jac=True, bounds=[(-15, 15)] * len(start), options={"maxiter": limit, "ftol": 1e-11})
    return dict(seed=seed, theta=result.x.tolist(), ll=-result.fun, iterations=result.nit, success=bool(result.success), message=str(result.message))


def shard(task, jobs, smoke=False):
    pairs, folds = cohort()
    model = MODELS[task // 6]
    fold = task % 6  # 5 means all-patient descriptive refit
    train = [pair for sid, pair in pairs.items() if folds[sid] != fold]
    runs = Parallel(n_jobs=jobs)(delayed(fit)(model, train, 20261231 + j, 2 if smoke else 1500) for j in range(2 if smoke else STARTS))
    best = max((r for r in runs if r["success"] or smoke), key=lambda r: r["ll"], default=None)
    if best is None:
        raise RuntimeError(f"No converged restart for {task}: {runs[0]['message']}")
    theta = np.array(best["theta"])
    scores = {}
    posterior = {}
    for sid, pair in pairs.items():
        if folds[sid] == fold:
            posterior[sid] = []
            ll = -objective(theta, model, [pair], posterior[sid])[0]
            scores[sid] = ll / sum(mask.sum() for _, _, mask in pair) / np.log(2)
    return dict(task=task, model=model, fold=fold, smoke=smoke, runs=runs, best=best, scores=scores, posterior=posterior)


def finalize(directory, smoke=False):
    _, folds = cohort()
    rows, params, checks, posterior = [], [], [], []
    for task in range(36):
        data = json.loads((directory / f"{task}.json").read_text())
        model, fold = MODELS[task // 6], task % 6
        if (data["task"], data["model"], data["fold"], data["smoke"]) != (task, model, fold, smoke):
            raise ValueError("Wrong shard")
        if set(data["scores"]) != set(folds.index[folds == fold]) or len(data["runs"]) != (2 if smoke else STARTS):
            raise ValueError("Incomplete scores or restarts")
        best = data["best"]
        if not smoke and not best["success"]:
            raise ValueError("Unconverged model")
        for sid, value in data["scores"].items():
            decoded = data["posterior"][sid]
            if [r["medication"] for r in decoded] != ["off", "on"]:
                raise ValueError("Incomplete paired posterior")
            posterior.extend(dict(subject_id=sid, model=model, fold=fold, **r) for r in decoded)
            rows.append(dict(subject_id=sid, model=model, fold=fold, bits_per_trial=value))
        checks.append(dict(model=model, fold=fold, converged=sum(r["success"] for r in data["runs"]), best_ll=best["ll"], bound_hit=max(map(abs, best["theta"])) >= 14.999))
        if fold == FOLDS:
            w, a, pi = unpack(np.array(best["theta"]), model)
            order = np.argsort(-w[0, :, 0])
            for m, med in enumerate(("off", "on")):
                for state, k in enumerate(order):
                    params.append(dict(model=model, medication=med, state=state + 1, initial=pi[k], stay=a[m, k, k] if a is not None else np.nan, **dict(zip(FEATURES, w[m, k]))))
    scores = pd.DataFrame(rows).pivot(index="subject_id", columns="model", values="bits_per_trial")
    if scores.shape != (26, 6) or not np.isfinite(scores.values).all():
        raise ValueError("Incomplete model comparison")
    diff = scores.sub(scores.M0, axis=0)
    summary = pd.DataFrame(dict(mean_bits=scores.mean(), gain_vs_M0=diff.mean(), se_gain=diff.sem(), patients_better=(diff > 0).sum()))
    # Descriptive resampling conditional on the fitted folds.
    rng = np.random.default_rng(20261231)
    resampled = diff.to_numpy()[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
    summary["ci_low"], summary["ci_high"] = np.percentile(resampled, [2.5, 97.5], axis=0)
    out = directory / "summary"
    out.mkdir()
    pd.DataFrame(posterior).to_csv(out / "held_out_posteriors.csv", index=False)
    scores.to_csv(out / "patient_scores.csv")
    summary.to_csv(out / "comparison.csv")
    pd.DataFrame(checks).to_csv(out / "diagnostics.csv", index=False)
    pd.DataFrame(params).to_csv(out / "full_fit.csv", index=False)
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("task", choices=[str(i) for i in range(36)] + ["finalize", "preflight"])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    directory = writable(args.directory / "check").parent
    if args.task == "preflight":
        if args.jobs < 2 or fit.__module__ == "__main__":
            raise RuntimeError("Preflight requires an imported module and parallel workers")
        for task in (0, 30):
            data = shard(task, args.jobs, smoke=True)
            json.dumps(data, allow_nan=False)
            print(f"Parallel preflight passed for {data['model']}", flush=True)
        return
    if args.task == "finalize":
        finalize(directory)
        return
    target = directory / f"{args.task}.json"
    if target.exists():
        raise FileExistsError(target)
    data = shard(int(args.task), args.jobs)
    with NamedTemporaryFile("w", dir=directory, delete=False) as tmp:
        json.dump(data, tmp, allow_nan=False)
    os.link(tmp.name, target)
    Path(tmp.name).unlink()


if __name__ == "__main__":
    main()
