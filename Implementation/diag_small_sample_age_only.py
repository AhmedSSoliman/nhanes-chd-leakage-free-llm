#!/usr/bin/env python3
"""Post hoc addition to diag_small_sample_selection.py: age-only logistic regression on the same draws.

Added after the main comparison was inspected, because every ranking places age first or second.
Output: outputs_v7/diagnostics/small_sample_selection_age_only.csv
"""
from pathlib import Path
import pandas as pd

main = Path(__file__).resolve().parent / "diag_small_sample_selection.py"
src = main.read_text()
g = {"__file__": str(main), "__name__": "ss_setup"}
exec(compile(src[:src.index("rows = []\nt0")], str(main), "exec"), g)   # same data, split and draws

rows = []
for n in g["SIZES"] + [len(g["train_df"])]:
    for r in range(g["REPEATS"] if n < len(g["train_df"]) else 1):
        sub = g["draw"](n, g["SEED"] + 1000 * r + n)
        rows.append({"n_train": n, "repeat": r, "cases": int(sub[g["TARGET"]].sum()), "Method": "Age only", "k": 1,
                     "AUROC": g["topk_auc"](sub, ["Age"], 1)})
pd.DataFrame(rows).to_csv(g["DIAG"] / "small_sample_selection_age_only.csv", index=False)
