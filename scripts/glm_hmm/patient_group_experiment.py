"""Stage the hand-picked cohort and fit independent pooled OFF and ON GLM-HMMs.

Run with no flags to stage the data, --mode smoke for a short end-to-end fit,
or --mode fit for the full state grid. Each invocation creates its own run folder.
"""

import argparse
import hashlib
from dataclasses import asdict, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from sklearn.model_selection import KFold

from config import main_config
from src.data_io import catalog
from src.data_io.paths import COMPILED, OUTPUTS, REPO, writable
from src.glm_hmm.cv_utils import select_best_n_states
from src.glm_hmm.data_preparation import process_sessions
from src.glm_hmm.fitting_utils import global_fit
from src.shared_glm_hmm.experiments import CONFIGS
from src.shared_glm_hmm.fitting import build_session_data, finetune_pooled
from src.utils.sessions import easy_accuracy_pct, recode_prior_trials, valid_trials


COHORT_FILE = REPO / "config" / "patient-testing.yaml"
MEDICATIONS = ("off", "on")
GROUPS = ("BOTH_BAD", "OFF_GOOD_ON_BAD", "OFF_BAD_ON_GOOD", "BOTH_GOOD")
MODEL = "XY__tgt"


def prepare_cohort(cohort_text):
    """Return the recoded trials and a manifest with one row per expected session."""
    groups = yaml.safe_load(cohort_text)
    if not isinstance(groups, dict) or set(groups) != set(GROUPS):
        raise ValueError("Patient config must contain the four OFF/ON performance groups")
    if any(not isinstance(ids, list) or any(not isinstance(pid, str) or not pid.strip() for pid in ids) for ids in groups.values()):
        raise ValueError("Each performance group must be a list of patient IDs")
    roster = pd.DataFrame([(pid, group) for group in GROUPS for pid in groups[group]], columns=["subject_id", "patient_group"])
    if roster.empty or roster.subject_id.duplicated().any():
        raise ValueError("The cohort must contain unique patient IDs")

    expected = roster.merge(pd.DataFrame({"medication": MEDICATIONS}), how="cross")
    expected["session_id"] = expected.subject_id + "_" + expected.medication
    compiled = catalog.load_block_sessions(session_ids=set(expected.session_id))
    main_trials = compiled[compiled.phase.eq("trial")]
    keys = ["session_id", "subject_id", "medication"]
    actual = main_trials[[*keys, "site", "prior", "session_filename", "group"]].drop_duplicates()
    manifest = expected.merge(actual, on=keys, how="left", validate="one_to_one")
    bad = manifest.loc[manifest.group.ne("pd") | ~manifest.prior.isin(("gr", "gl", "rr", "rl")), "session_id"]
    if not bad.empty:
        raise ValueError(f"Missing or incompatible main-task sessions: {', '.join(bad)}")

    trials = recode_prior_trials(main_trials)
    for column in ("choice", "target", "outcome", "color", "signed_coherence"):
        trials[column] = pd.to_numeric(trials[column])
    trials["patient_group"] = trials.subject_id.map(roster.set_index("subject_id").patient_group)
    # Keep the 0.20 session ID convention in the experiment outputs.
    trials["session_id"] = trials.session_id.str.upper()
    manifest["compiled_session_id"] = manifest.session_id
    manifest["session_id"] = manifest.session_id.str.upper()
    manifest["compiled_sha256"] = [hashlib.sha256(catalog.path(f"compiled_{s.site}_session", filename=s.session_filename).read_bytes()).hexdigest() for s in manifest.itertuples()]
    min_rt = main_config.BEHAVIOR.min_rt
    valid = valid_trials(trials, min_rt)
    manifest["main_trials"] = manifest.session_id.map(trials.groupby("session_id").size())
    manifest["valid_trials_at_rt_floor"] = manifest.session_id.map(valid.groupby("session_id").size()).fillna(0).astype(int)
    manifest["easy_accuracy_pct"] = manifest.session_filename.map(easy_accuracy_pct(trials, min_rt))
    manifest["missing_stimulus_trials"] = manifest.session_id.map(trials[["color", "signed_coherence"]].isna().any(axis=1).groupby(trials.session_id).sum())
    return trials, valid, manifest.drop(columns="group")


def prepare_models(trials, manifest, config, seed):
    """Keep the original sequences and mask. Give only missing masked predictors finite placeholders."""
    data = trials.copy()
    mask = data.choice.isna()
    predictors = ["color", "signed_coherence"]
    if data.loc[~mask, predictors + ["target", "outcome"]].isna().any().any():
        raise ValueError("Observed choices are missing GLM-HMM predictors or outcomes")
    data.loc[mask, predictors] = data.loc[mask, predictors].fillna(0)
    for column in ("choice", "target", "outcome"):
        data[column] = data[column].fillna(-1).astype(int)
    session_ids = manifest.session_id.tolist()
    unnormalized, inputs, choices, masks, invalid = process_sessions(data, session_ids, config, seed=seed)
    if not all(len(x) >= 2 and np.isfinite(x).all() and m.any() for x, m in zip(inputs, masks, strict=True)):
        raise ValueError("Every session needs at least two model trials, finite predictors, and an observed choice")
    session_data = build_session_data(session_ids, inputs, unnormalized, choices, masks, invalid, config)
    return dict(zip(session_ids, zip(choices, inputs, masks, strict=True), strict=True)), session_data


def score_grid(sequences, config, seed, jobs):
    """Run the original global fitter and retain the best restart at each K."""
    choices, inputs, masks = map(list, zip(*sequences, strict=True))
    np.random.seed(seed)
    models, traces = global_fit(
        choices,
        inputs,
        masks,
        state_range=config.state_range,
        n_initializations=config.n_inits,
        fitting_method=config.fitting_method,
        n_iters=config.n_iter_global,
        tolerance=config.tolerance,
        prior_sigma=config.prior_sigma,
        n_jobs=jobs,
    )
    best = {}
    diagnostics = []
    for k in config.state_range:
        likelihoods = np.array([m.log_likelihood(choices, inputs=inputs, masks=masks) for m in models[k]])
        finite = np.isfinite(likelihoods)
        if not finite.any():
            raise RuntimeError(f"All training fits yielded nonfinite likelihoods at K={k}")
        i = int(np.argmax(np.where(finite, likelihoods, -np.inf)))
        best[k] = models[k][i]
        trace = traces[k][i]
        diagnostics.append(
            {
                "states": int(k),
                "restart": i,
                "train_log_likelihood": likelihoods[i],
                "em_iterations": len(trace) - 1,
                "last_em_objective_change": abs(trace[-1] - trace[-2]),
            }
        )
    return best, pd.DataFrame(diagnostics)


def score_medication(sequences, manifest, folds, config, seed, jobs):
    """Score the requested state counts for one medication on the recorded patient folds."""
    test_scores = []
    training = []
    fold_models = {k: [] for k in config.state_range}
    for fold in range(config.k_folds):
        held_out = manifest.subject_id.map(folds).eq(fold)
        train = [sequences[s] for s in manifest.loc[~held_out, "session_id"]]
        test_ids = manifest.loc[held_out, "session_id"]
        models, diagnostics = score_grid(train, config, seed + fold, jobs)
        for k, model in models.items():
            fold_models[k].append(model)
            for session_id in test_ids:
                y, x, mask = sequences[session_id]
                test_scores.append({"states": int(k), "fold": fold, "session_id": session_id, "test_log_likelihood": model.log_likelihood(y, inputs=x, masks=mask), "test_trials": int(mask.sum())})
        training.append(diagnostics.assign(fold=fold))

    scores = pd.DataFrame(test_scores)
    if not np.isfinite(scores.test_log_likelihood).all():
        raise RuntimeError("Nonfinite held-out log likelihood")
    return {"scores": scores, "training": pd.concat(training, ignore_index=True), "models": fold_models}


def finalize_medication(sequences, session_data, manifest, scored, config, jobs, directory, *, finetune_iters):
    """Select K from complete held-out scores, then run the original finetunes."""
    session_ids = manifest.session_id.tolist()
    scores = scored["scores"].sort_values(["fold", "states"], kind="stable").reset_index(drop=True)
    expected = pd.MultiIndex.from_product([config.state_range, session_ids], names=["states", "session_id"])
    actual = pd.MultiIndex.from_frame(scores[["states", "session_id"]])
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Incomplete or duplicate held-out scores for {directory.name}")
    pooled = scores.groupby(["states", "fold"])[["test_log_likelihood", "test_trials"]].sum().unstack()
    cv = {
        "state_range": config.state_range,
        "test_ll": pooled.test_log_likelihood.to_numpy(),
        "n_test_trials": pooled.test_trials.to_numpy(),
        "models": scored["models"],
    }
    data = {sid: session_data[sid] for sid in session_ids}
    selection = select_best_n_states(cv, data, rule=config.selection_rule, tol=config.selection_tol)
    best_k = selection["best"]
    bundle = {"group_pooled_cv": cv, "data": data, "config": config.to_serializable(MODEL)}
    for fold, training in scored["training"].groupby("fold"):
        catalog.write(training.drop(columns="fold").sort_values("states"), directory / f"fold_{fold}_training.csv", index=False)
    catalog.write(scores, directory / "held_out_sessions.csv", index=False)
    catalog.write({key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in selection.items() if key != "marginal_gain"}, directory / "state_selection.json")
    finetuned = finetune_pooled(bundle, best_k, n_iters=finetune_iters, n_jobs=jobs)
    final_model = finetuned["pooled"]
    diagnostics = []
    for sid in session_ids:
        y, x, mask = sequences[sid]
        model = finetuned["models"][sid]
        trace = finetuned["fit_lls"][sid]
        log_likelihood = model.log_likelihood(y, inputs=x, masks=mask)
        if not np.isfinite(log_likelihood) or not np.isfinite(trace).all():
            raise RuntimeError(f"Nonfinite session fit for {sid}")
        diagnostics.append({"session_id": sid, "states": best_k, "initial_fold": finetuned["best_folds"][sid], "train_log_likelihood": log_likelihood, "em_iterations": len(trace) - 1})
    if not np.isfinite(finetuned["pooled_fit_ll"]).all():
        raise RuntimeError(f"Nonfinite pooled fit for {directory.name}")
    catalog.write(pd.DataFrame(diagnostics), directory / "session_training.csv", index=False)
    catalog.write(pd.DataFrame({"em_iteration": np.arange(len(finetuned["pooled_fit_ll"])), "em_objective": finetuned["pooled_fit_ll"]}), directory / "final_training.csv", index=False)
    catalog.write({"model": finetuned, "best_k": best_k, "cv_type": "pooled_cv", "data": data, "config": bundle["config"]}, directory / "model_final.pkl")
    catalog.write(final_model, directory / "model.pkl")

    # Keep these summaries on the common, medication-specific state basis.
    rows = []
    for session in manifest.itertuples():
        y, x, mask = sequences[session.session_id]
        posterior = final_model.expected_states(y, input=x, mask=mask)[0]
        occupancy = posterior[mask[:, 0]].mean(axis=0)
        states = final_model.most_likely_states(y, input=x, mask=mask)
        switches = np.count_nonzero(np.diff(states))
        color_weights = -final_model.observations.params[:, 0, config.model_features.index("color")]
        rows.append(
            {
                "session_id": session.session_id,
                "subject_id": session.subject_id,
                "patient_group": session.patient_group,
                "medication": session.medication,
                "occupancy_weighted_color_log_odds": float(occupancy @ color_weights),
                "switches_per_100_transitions": 100 * switches / (len(states) - 1),
                "mean_decoded_dwell_trials": len(states) / (switches + 1),
                **{f"occupancy_state_{i + 1}": value for i, value in enumerate(occupancy)},
            }
        )
    return pd.DataFrame(rows)


def stage_run(mode, seed, jobs):
    cohort_text = COHORT_FILE.read_text()
    trials, valid, manifest = prepare_cohort(cohort_text)
    config = CONFIGS[MODEL]
    finetune_iters = 2500
    if mode == "smoke":
        config = replace(config, state_range=np.arange(1, 3), k_folds=2, n_inits=2, n_iter_global=3)
        finetune_iters = 3
    sequences, session_data = prepare_models(trials, manifest, config, seed)
    manifest["model_trials"] = manifest.session_id.map({sid: len(frame) for sid, frame in session_data.items()})
    manifest["model_observed_choices"] = manifest.session_id.map({sid: int(frame["mask"].sum()) for sid, frame in session_data.items()})
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{mode}"
    directory = writable(OUTPUTS / "patient-group-glm-hmm" / run_id)
    directory.mkdir(exist_ok=False)
    (directory / COHORT_FILE.name).write_text(cohort_text)
    settings = {
        **asdict(config),
        "state_range": config.state_range.tolist(),
        "model": MODEL,
        "mode": mode,
        "seed": seed,
        "jobs": jobs,
        "finetune_iters": finetune_iters,
        "model_features": config.model_features,
        "compiled_root": str(COMPILED),
        "compiled_inputs_sha256": hashlib.sha256(manifest.sort_values("session_id")[["session_id", "compiled_sha256"]].to_csv(index=False, lineterminator="\n").encode()).hexdigest(),
        "color_coding": "0=equal, 1=prior",
        "valid_table_min_rt_ms": main_config.BEHAVIOR.min_rt,
    }
    # The old block-CV settings do not apply to the patient-held-out fitter.
    del settings["n_iter_cv"], settings["n_inits_cv"]
    catalog.write(settings, directory / "settings.json")
    catalog.write(trials, directory / "preprocessed" / "all_trials.parquet", index=False)
    catalog.write(valid, directory / "preprocessed" / "valid_trials.parquet", index=False)
    catalog.write(manifest, directory / "preprocessed" / "sessions.csv", index=False)
    folds = {}
    if mode != "prepare":
        patients = manifest.subject_id.drop_duplicates().sort_values().reset_index(drop=True)
        for fold, (_, held_out) in enumerate(KFold(config.k_folds, shuffle=True, random_state=seed).split(patients)):
            folds.update(dict.fromkeys(patients.iloc[held_out], fold))
        catalog.write(pd.Series(folds, name="fold").rename_axis("subject_id").reset_index(), directory / "preprocessed" / "folds.csv", index=False)
    return directory, config, manifest, sequences, session_data, folds, finetune_iters


def save_summaries(summaries, sequences, directory):
    sessions = pd.concat(summaries, ignore_index=True)
    catalog.write(sessions, directory / "summaries" / "sessions.csv", index=False)
    metrics = ["occupancy_weighted_color_log_odds", "switches_per_100_transitions", "mean_decoded_dwell_trials"]
    paired = sessions.pivot(index=["subject_id", "patient_group"], columns="medication", values=metrics)
    changes = paired.xs("on", axis=1, level="medication") - paired.xs("off", axis=1, level="medication")
    catalog.write(changes.add_suffix("_on_minus_off").reset_index(), directory / "summaries" / "paired_changes.csv", index=False)
    by_group = changes.groupby("patient_group").agg(["count", "mean", "median"])
    by_group.columns = [f"{metric}_{stat}" for metric, stat in by_group.columns]
    catalog.write(by_group.reset_index(), directory / "summaries" / "group_changes.csv", index=False)

    # Compare both pooled models on the same observed design rows. Labels may differ
    # even when the models select the same K, so report distances before interpreting matches.
    common_inputs = np.concatenate([x[mask[:, 0]] for _, x, mask in sequences.values()])
    off, on = [catalog.read(directory / "fits" / med / "model.pkl") for med in MEDICATIONS]
    off_probs = expit(-(common_inputs @ off.observations.params[:, 0, :].T))
    on_probs = expit(-(common_inputs @ on.observations.params[:, 0, :].T))
    distances = np.sqrt(np.mean((off_probs[:, :, None] - on_probs[:, None, :]) ** 2, axis=0))
    off_states, on_states = linear_sum_assignment(distances)
    candidates = pd.DataFrame(distances, index=np.arange(1, off.K + 1), columns=np.arange(1, on.K + 1))
    candidates = candidates.rename_axis(index="off_state", columns="on_state").stack().rename("choice_probability_rmse").reset_index()
    matches = set(zip(off_states + 1, on_states + 1, strict=True))
    candidates["assignment_candidate"] = [(off_state, on_state) in matches for off_state, on_state in candidates[["off_state", "on_state"]].itertuples(index=False, name=None)]
    catalog.write(candidates, directory / "summaries" / "state_match_candidates.csv", index=False)


def run(mode, seed, jobs):
    directory, config, manifest, sequences, session_data, folds, finetune_iters = stage_run(mode, seed, jobs)
    if mode != "prepare":
        summaries = []
        for med in MEDICATIONS:
            medication = manifest[manifest.medication.eq(med)]
            scored = score_medication(sequences, medication, folds, config, seed, jobs)
            summaries.append(finalize_medication(sequences, session_data, medication, scored, config, jobs, directory / "fits" / med, finetune_iters=finetune_iters))
        save_summaries(summaries, sequences, directory)
    print(f"Saved {mode} run to {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "smoke", "fit"), default="prepare")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    run(args.mode, args.seed, args.jobs)


if __name__ == "__main__":
    main()
