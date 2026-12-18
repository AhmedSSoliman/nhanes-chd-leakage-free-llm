#!/usr/bin/env python3
"""Age spread and age-only discrimination in each subgroup of 07_subgroup_performance.csv.

Uses the pipeline's own cleaning and subgroup definitions (run_chd_v7.py, Cell 24). CPU only, about a minute.
Output: outputs_v7/diagnostics/age_by_subgroup.csv
"""
import re
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7"
src = (HERE / "run_chd_v7.py").read_text()
cut = src.index("y_all = df[TARGET].values")
g = {"__name__": "chd_setup", "__file__": str(HERE / "run_chd_v7.py")}   # lets the pipeline find the project folder
exec(compile(src[:src.index("\n", cut) + 1], "run_chd_v7_setup", "exec"), g)
cell = re.split(r"(?m)^# %% \[Cell 24\]\n", src)[1]
exec(compile(cell[:cell.index("def subgroup_table")], "run_chd_v7_cell24", "exec"), g)
df, y = g["df"], g["y_all"]


def row(grouping, level, m):
    """One output row for a subgroup: size, cases, spread of age and the AUROC of age alone."""
    return {"Grouping": grouping, "Subgroup": level, "n": int(m.sum()), "Cases": int(y[m].sum()),
            "Age SD": df["Age"][m].std(), "Age-only AUROC": roc_auc_score(y[m], df["Age"][m])}


rows = [row("All", "all", (y >= 0))]
table = pd.read_csv(OUT / "tables" / "07_subgroup_performance.csv").drop_duplicates(["Grouping", "Subgroup"])
for r in table.itertuples():
    rows.append(row(r.Grouping, r.Subgroup, (g["subgroups"][r.Grouping].astype(str) == r.Subgroup).values))
    assert (rows[-1]["n"], rows[-1]["Cases"]) == (r.n, r.Cases), f"subgroup mismatch: {r.Grouping} {r.Subgroup}"
out = pd.DataFrame(rows)
out.to_csv(OUT / "diagnostics" / "age_by_subgroup.csv", index=False)
print(out.round(3).to_string(index=False))
