from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

base = Path("outputs/patient-group-glm-hmm/20261214T182519654892Z-fit")
s = base / "joint-20261231T025738Z-583270/summary"
d = pd.read_csv(s / "diagnostics.csv")
assert len(d) == 36 and d.converged.eq(20).all() and not d.bound_hit.any()
p = pd.read_csv(s / "patient_scores.csv").set_index("subject_id", verify_integrity=True)
g = p.subtract(p.M0, axis=0).drop(columns="M0")
np.testing.assert_allclose(g.mean(), pd.read_csv(s / "comparison.csv", index_col=0).loc[g.columns, "gain_vs_M0"])
m = pd.read_csv(base / "results/motor_labels_2026-12-31.csv").set_index("subject_id", verify_integrity=True)
td = g.loc[m.trem_vs_brady_type.eq("tremor")].to_numpy()
bd = g.loc[m.trem_vs_brady_type.eq("bradykinetic")].to_numpy()
assert len(td) == len(bd) == 7
delta = td.mean(0) - bd.mean(0)
a = np.vstack([td, bd])
null = 2 * (a[np.array(list(combinations(range(14), 7)))].mean(1) - a.mean(0))
pval = (abs(null) >= abs(delta) - 1e-14).mean(0)
idx = pval.argsort()
adj = np.empty_like(pval)
adj[idx] = np.minimum(1, np.maximum.accumulate(pval[idx] * np.arange(5, 0, -1)))
print(pd.DataFrame(dict(td=td.mean(0), bd=bd.mean(0), delta=delta, holm=adj), index=g.columns))
f = pd.read_csv(s / "full_fit.csv").query("model=='M0' and medication=='off'")
print(f[["stimulus", "color"]], 1 / (1 - f.stay))
print(g.join(m.patient_group).groupby("patient_group").mean())
