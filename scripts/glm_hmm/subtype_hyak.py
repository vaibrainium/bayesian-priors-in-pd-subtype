"""Run original state selection and session refits within each behavioral group."""

import argparse
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.glm_hmm.patient_group_experiment import MEDICATIONS
from scripts.glm_hmm.patient_group_hyak import finish_run, load_sequences, read_run, score_shard
from src.data_io import catalog
from src.data_io.paths import writable
from src.glm_hmm.config import GlmHmmConfig

SOURCE = "20261214T182519654892Z-fit"
GROUPS = ("BOTH_BAD", "BOTH_GOOD", "OFF_GOOD_ON_BAD", "OFF_BAD_ON_GOOD")
N_STATES = 6


def stage(destination, smoke=False):
    source, settings, config = read_run(SOURCE)
    manifest, _, original_data, folds = load_sequences(source, config, settings["seed"])
    trials = catalog.read(source / "preprocessed/all_trials.parquet")
    if set(manifest.patient_group) != set(GROUPS):
        raise ValueError("Unexpected behavioral groups")
    with TemporaryDirectory(prefix=".stage-", dir=destination.parent) as temp:
        root = Path(temp) / "inputs"
        for group in GROUPS:
            subset = manifest[manifest.patient_group.eq(group)]
            patients = sorted(subset.subject_id.unique())
            if not subset.groupby("subject_id").medication.apply(lambda x: sorted(x) == ["off", "on"]).all():
                raise ValueError(f"Incomplete paired design for {group}")
            original = {sid: folds[sid] for sid in patients}
            remap = {fold: i for i, fold in enumerate(sorted(set(original.values())))}
            assignments = {sid: i for i, sid in enumerate(patients)} if len(patients) == 2 else {sid: remap[original[sid]] for sid in patients}
            if len(set(assignments.values())) < 2:
                raise ValueError(f"No independent training fold for {group}")
            group_settings = {
                **settings,
                "source_run": SOURCE,
                "patient_group": group,
                "smoke": smoke,
                "k_folds": len(set(assignments.values())),
                "state_range": list(range(1, (2 if smoke else N_STATES) + 1)),
            }
            if smoke:
                group_settings.update(n_inits=2, n_iter_global=3, finetune_iters=3)
            folder = root / group
            catalog.write(group_settings, folder / "settings.json")
            catalog.write(subset, folder / "preprocessed/sessions.csv", index=False)
            catalog.write(trials[trials.session_id.isin(subset.session_id)], folder / "preprocessed/all_trials.parquet")
            catalog.write(pd.DataFrame(assignments.items(), columns=["subject_id", "fold"]), folder / "preprocessed/folds.csv", index=False)
            _, _, data, _ = load_sequences(folder, configuration(group_settings), settings["seed"])
            for sid, design in data.items():
                pd.testing.assert_frame_equal(design, original_data[sid])
            print(f"{group}: {len(patients)} paired patients, {group_settings['k_folds']} folds")
        root.rename(destination)


def configuration(settings):
    config = GlmHmmConfig(**{f.name: settings[f.name] for f in fields(GlmHmmConfig) if f.name in settings})
    return replace(config, state_range=np.asarray(config.state_range))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["stage", "score", "finalize", "summarize"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    destination = writable(args.directory).resolve()
    if args.step == "stage":
        stage(destination, args.smoke)
        return
    if args.step == "summarize":
        rows = []
        for group in GROUPS:
            folder = destination / group
            meta = catalog.read(folder / "settings.json")
            patients = catalog.read(folder / "preprocessed/folds.csv")
            for med in MEDICATIONS:
                fit = folder / "results/fits" / med
                bundle = catalog.read(fit / "model_final.pkl")
                expected = set(catalog.read(folder / "preprocessed/sessions.csv").query("medication == @med").session_id)
                if set(bundle["model"]["models"]) != expected:
                    raise ValueError(f"Incomplete session fits for {group} {med}")
                rows.append(dict(patient_group=group, medication=med, patients=len(patients), folds=meta["k_folds"], selected_states=bundle["best_k"], smoke=meta["smoke"]))
        table = pd.DataFrame(rows)
        table.to_csv(destination / "state_counts.csv", mode="x", index=False)
        print(table.to_string(index=False))
        return
    width = len(MEDICATIONS) * (2 if args.smoke else N_STATES)
    limit = len(GROUPS) * (width if args.step == "score" else 1)
    if args.task is None or not 0 <= args.task < limit:
        parser.error(f"--task must be in 0–{limit - 1}")
    group = GROUPS[args.task // width if args.step == "score" else args.task]
    folder = destination / group
    settings = catalog.read(folder / "settings.json")
    if args.smoke != settings["smoke"]:
        raise ValueError("Run mode differs from staged settings")
    config = configuration(settings)
    if args.step == "score":
        jobs = [(med, int(k)) for med in MEDICATIONS for k in config.state_range]
        med, k = jobs[args.task % width]
        score_shard(folder, med, k, config, settings["seed"], args.jobs)
    else:
        finish_run(folder, settings, config, args.jobs)


if __name__ == "__main__":
    main()
