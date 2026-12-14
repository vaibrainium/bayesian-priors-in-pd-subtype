"""Stage, score, and finish the patient-group GLM-HMM Slurm array."""

import argparse
import re
from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd

from scripts.glm_hmm.patient_group_experiment import (
    MEDICATIONS,
    finalize_medication,
    prepare_models,
    save_summaries,
    score_medication,
    stage_run,
)
from src.data_io import catalog
from src.data_io.paths import OUTPUTS, writable
from src.glm_hmm.config import GlmHmmConfig


def read_run(run_id):
    if not re.fullmatch(r"\d{8}T\d{12}Z-(fit|smoke)", run_id):
        raise ValueError(f"Invalid run ID: {run_id}")
    directory = OUTPUTS / "patient-group-glm-hmm" / run_id
    settings = catalog.read(directory / "settings.json")
    config = GlmHmmConfig(**{field.name: settings[field.name] for field in fields(GlmHmmConfig) if field.name in settings})
    config = replace(config, state_range=np.asarray(config.state_range))
    return directory, settings, config


def load_sequences(directory, config, seed):
    preprocessed = directory / "preprocessed"
    manifest = catalog.read(preprocessed / "sessions.csv")
    trials = catalog.read(preprocessed / "all_trials.parquet")
    folds = catalog.read(preprocessed / "folds.csv").set_index("subject_id").fold.to_dict()
    if set(folds) != set(manifest.subject_id) or set(folds.values()) != set(range(config.k_folds)):
        raise ValueError("Staged patient folds do not cover the cohort or all folds")
    sequences, session_data = prepare_models(trials, manifest, config, seed)
    return manifest, sequences, session_data, folds


def shard_path(directory, med, k):
    return directory / "shards" / med / f"k{k}.pkl"


def score_shard(directory, med, k, config, seed, jobs):
    path = writable(shard_path(directory, med, k))
    if path.is_file():
        print(f"Already complete: {path}")
        return
    manifest, sequences, _, folds = load_sequences(directory, config, seed)
    one_state_count = replace(config, state_range=np.array([k]))
    result = score_medication(sequences, manifest[manifest.medication.eq(med)], folds, one_state_count, seed, jobs)
    temp = path.with_name(f".{uuid4().hex}.pkl")
    try:
        catalog.write(result, temp)
        # Publish a complete shard without replacing a result from a duplicate job.
        path.hardlink_to(temp)
    except FileExistsError:
        print(f"Another job completed: {path}")
    finally:
        temp.unlink(missing_ok=True)


def finish_run(directory, settings, config, jobs):
    destination = directory / "results"
    if destination.is_dir():
        print(f"Already complete: {destination}")
        return
    missing = [str(shard_path(directory, med, k)) for med in MEDICATIONS for k in config.state_range if not shard_path(directory, med, k).is_file()]
    if missing:
        raise FileNotFoundError("Missing array shards:\n" + "\n".join(missing))
    manifest, sequences, session_data, folds = load_sequences(directory, config, settings["seed"])
    with TemporaryDirectory(prefix=".finalize-", dir=directory) as temporary:
        pending = Path(temporary) / "results"
        summaries = []
        for med in MEDICATIONS:
            shards = {k: catalog.read(shard_path(directory, med, k)) for k in config.state_range}
            scored = {
                "scores": pd.concat([shard["scores"] for shard in shards.values()], ignore_index=True),
                "training": pd.concat([shard["training"] for shard in shards.values()], ignore_index=True),
                "models": {k: shard["models"][k] for k, shard in shards.items()},
            }
            expected_folds = manifest.set_index("session_id").subject_id.map(folds)
            if not scored["scores"].fold.eq(scored["scores"].session_id.map(expected_folds)).all():
                raise ValueError(f"{med} shards disagree with the staged patient fold assignments")
            medication = manifest[manifest.medication.eq(med)]
            summaries.append(finalize_medication(sequences, session_data, medication, scored, config, jobs, pending / "fits" / med, finetune_iters=settings["finetune_iters"]))
        save_summaries(summaries, sequences, pending)
        pending.rename(destination)
    print(f"Saved results to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="step", required=True)
    stage = subparsers.add_parser("stage")
    stage.add_argument("--smoke", action="store_true")
    stage.add_argument("--seed", type=int, default=42)
    for step in ("list", "shard", "finalize"):
        command = subparsers.add_parser(step)
        command.add_argument("run_id")
        if step == "list":
            command.add_argument("--expected-inputs")
        else:
            command.add_argument("--jobs", type=int, default=1)
        if step == "shard":
            command.add_argument("job_id", type=int)
    args = parser.parse_args()
    if args.step == "stage":
        directory, *_ = stage_run("smoke" if args.smoke else "fit", args.seed, jobs=1)
        print(directory.name)
        return

    directory, settings, config = read_run(args.run_id)
    jobs = [(med, int(k)) for med in MEDICATIONS for k in config.state_range]
    if args.step == "list":
        fingerprint = settings["compiled_inputs_sha256"]
        if args.expected_inputs and fingerprint != args.expected_inputs:
            parser.error(f"staged compiled-input fingerprint {fingerprint} differs from expected {args.expected_inputs}")
        print(len(jobs))
        print(f"Compiled-input SHA-256: {fingerprint}")
        for index, (med, k) in enumerate(jobs):
            print(f"{index}: {med.upper()} K={k}")
    elif args.step == "shard":
        if not 0 <= args.job_id < len(jobs):
            parser.error(f"job_id must be in 0–{len(jobs) - 1}")
        med, k = jobs[args.job_id]
        score_shard(directory, med, k, config, settings["seed"], args.jobs)
    else:
        finish_run(directory, settings, config, args.jobs)


if __name__ == "__main__":
    main()
