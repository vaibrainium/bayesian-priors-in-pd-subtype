"""List prior motor labels once per patient in the manual cohort."""

from pathlib import Path

import pandas as pd

run = Path("outputs/patient-group-glm-hmm/20261214T182519654892Z-fit")
sessions = pd.read_csv(run / "preprocessed/sessions.csv")
label = "trem_vs_brady_type"
sources = [
    "/mnt/pd-data/processed/metadata/updrs.csv",
    "/mnt/pd-data/processed2/metadata/updrs_accu_60.csv",
]
tables = []
for source in sources:
    updrs = pd.read_csv(source, usecols=["session_id", label])
    joined = sessions.merge(updrs, on="session_id", validate="1:1")
    assert len(joined) == len(sessions) == 52
    joined[label] = joined[label].fillna("missing")
    assert joined.groupby("subject_id")[label].nunique().eq(1).all()
    tables.append(joined[["patient_group", "subject_id", "site", label]].drop_duplicates())
pd.testing.assert_frame_equal(*tables)
patients = tables[0]
assert len(patients) == patients.subject_id.nunique() == 26
print(patients.groupby(["patient_group", label]).subject_id.agg(", ".join))
print(pd.crosstab(patients.site, patients[label]))
for source in Path("/mnt/pd-data/processed2").glob("processed_metadata*60.csv"):
    old = pd.read_csv(source)
    print(source.name, old.loc[old.subject_id.isin(patients.loc[patients[label] == "missing", "subject_id"]), label].notna().sum())
patients.to_csv(run / "results/motor_labels_2026-12-31.csv", index=False, mode="x")
