#!/usr/bin/env python3
"""Experiment C follow-up: confidence intervals for the causal critique and a second, independent rater.

No language model is run here. The script reads the labels that run_chd_v7.py already saved and does three things.

1. Intervals. For each model it computes Cohen's kappa and raw agreement with the reference labels, with 95%
   bootstrap intervals over the 21 associations (5,000 resamples, the pipeline seed, the same scheme as
   diag_critic_structured.py). Output: diagnostics/critic_agreement_ci.csv

2. Blinded form. It writes diagnostics/second_rater/critic_second_rater_form.xlsx for a second rater, ideally a
   clinician who did not write the reference labels. The form shows each rater exactly what each model was shown
   (the data description, the variable and its age-adjusted association) plus the category definitions. It does not
   show the reference labels or any model answer. Associations are listed in a random order fixed by the seed.

3. Second rater. When the completed form is saved as diagnostics/second_rater/critic_second_rater_returned.xlsx,
   the script also computes the agreement between the two human raters (kappa with 95% bootstrap interval), the
   agreement of each model with the second rater, and lists every association on which the raters disagree.
   Outputs: critic_second_rater_summary.csv and critic_second_rater_disagreements.csv in diagnostics/second_rater/.

Run from Implementation/:  python diag_critic_agreement.py   (a few seconds, no GPU)
"""
import contextlib, io, json, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
PIPE = HERE / "run_chd_v7.py"
V7 = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7"
OUT = V7 / "diagnostics"
RATER = OUT / "second_rater"
FORM, RETURNED = RATER / "critic_second_rater_form.xlsx", RATER / "critic_second_rater_returned.xlsx"

# Load the pipeline's settings and data dictionary (Cells 3 and 5 only: config, seed, variable labels).
scratch = Path(os.getenv("TMPDIR", "/tmp")) / "chd_diag_out"
code, n_sub = re.subn(r'"out_dir": [^\n]+', f'"out_dir": "{scratch}",', PIPE.read_text())
assert n_sub == 1, "out_dir not redirected: this script must never write to outputs_v7/tables or figures"
code = code.replace('CHD_LLM_ENGINE", "hf"', 'CHD_LLM_ENGINE", "none"')
os.environ["CHD_LLM_ENGINE"] = "none"
cells = re.split(r'(?=^# %% \[Cell \d+\])', code, flags=re.M)
keep = [c for c in cells if not c.startswith("# %%") or re.match(r"# %% \[Cell (3|5)\]", c)]
g = {"__name__": "diag", "__file__": str(PIPE)}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("\n".join(keep), str(PIPE), "exec"), g)
SEED = g["SEED"]
DEFS = json.loads((OUT / "critic_structured_prompts.json").read_text())["definitions"]   # fuller definitions
CATS = list(DEFS)                       # the five category keys, in the pipeline's order

crit = pd.read_csv(V7 / "tables" / "14b_causal_critic.csv").set_index("Variable")
VARS = list(crit.index)
MODELS = [c for c in crit.columns if c not in ("Observed association", "Reference")]
y = crit["Reference"].values

# Resample associations with replacement; the same resamples are used for every comparison (paired).
rng = np.random.default_rng(SEED)
BOOT = [rng.integers(0, len(VARS), len(VARS)) for _ in range(5000)]


def agreement(a, b) -> dict:
    """Kappa and raw agreement between two label vectors, each with a 95% bootstrap interval over associations."""
    a, b = np.asarray(a), np.asarray(b)
    with np.errstate(all="ignore"):
        kb = np.array([cohen_kappa_score(a[i], b[i]) for i in BOOT])
    ab = np.array([(a[i] == b[i]).mean() for i in BOOT])
    return {"Kappa": cohen_kappa_score(a, b), "Kappa lo": np.nanpercentile(kb, 2.5), "Kappa hi": np.nanpercentile(kb, 97.5),
            "Agreement": (a == b).mean(), "Agreement lo": np.percentile(ab, 2.5), "Agreement hi": np.percentile(ab, 97.5)}


# 1. Intervals for the pipeline's own critique (Table 14c).
ci = pd.DataFrame({m: agreement(y, crit[m].values) for m in MODELS}).T
ci.index.name = "Model"
ci.to_csv(OUT / "critic_agreement_ci.csv")
print(ci.round(3).to_string())

# 2. Blinded form for the second rater.
RATER.mkdir(exist_ok=True)
order = np.random.default_rng(SEED + 1).permutation(len(VARS))
setting = ("Data: a cross-sectional US national health examination survey of adults. The outcome is whether the person "
           "reports ever being told by a doctor that they have coronary heart disease (prevalent, already diagnosed "
           "disease). Predictors were measured at the survey visit, after any diagnosis.")
form = pd.DataFrame([{"Item": k + 1, "Variable": g["DATA_DICT"][VARS[i]][0],
                      "Observed age-adjusted association with the outcome": crit.loc[VARS[i], "Observed association"],
                      "Category": "", "Comment (optional)": ""} for k, i in enumerate(order)])
key = pd.DataFrame({"Item": range(1, len(VARS) + 1), "Variable code": [VARS[i] for i in order]})
instr = pd.DataFrame({"Instructions": [
    setting, "",
    "For each association on the 'Rating' sheet, choose the single most likely explanation from the drop-down list "
    "in the Category column. Work alone, without looking at any other rating or at the study papers.",
    "Use only the information given and your clinical and epidemiological knowledge. Add a comment if you are unsure.",
    "", "Categories:"] + [f"{c}: {DEFS[c]}" for c in CATS] + [
    "", "When done, save the file as critic_second_rater_returned.xlsx and return it."]})
with pd.ExcelWriter(FORM, engine="openpyxl") as xw:
    instr.to_excel(xw, "Instructions", index=False)
    form.to_excel(xw, "Rating", index=False)
    key.to_excel(xw, "Key", index=False)
    from openpyxl.worksheet.datavalidation import DataValidation
    ws = xw.sheets["Rating"]
    dv = DataValidation(type="list", formula1='"' + ",".join(CATS) + '"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(f"D2:D{len(VARS) + 1}")
    for col, w in zip("ABCDE", (6, 34, 70, 28, 40)):
        ws.column_dimensions[col].width = w
    xw.sheets["Instructions"].column_dimensions["A"].width = 140
    xw.sheets["Key"].sheet_state = "hidden"           # maps items back to variables; not needed by the rater
print(f"Blinded form: {FORM}")

# 3. Second rater, once the completed form is back.
if RETURNED.exists():
    r = pd.read_excel(RETURNED, sheet_name="Rating").merge(pd.read_excel(RETURNED, sheet_name="Key"), on="Item")
    r["Category"] = r["Category"].astype(str).str.strip()
    bad = r[~r["Category"].isin(CATS)]
    assert bad.empty, f"Missing or unknown categories for items {bad['Item'].tolist()}"
    r2 = r.set_index("Variable code").loc[VARS, "Category"].values
    rows = [{"Comparison": "Reference rater vs second rater", **agreement(y, r2)}]
    rows += [{"Comparison": f"{m} vs second rater", **agreement(r2, crit[m].values)} for m in MODELS]
    pd.DataFrame(rows).to_csv(RATER / "critic_second_rater_summary.csv", index=False)
    dis = crit.loc[y != r2, ["Observed association", "Reference"]].assign(**{"Second rater": r2[y != r2]})
    dis.to_csv(RATER / "critic_second_rater_disagreements.csv")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"{len(dis)} of {len(VARS)} associations labelled differently by the two raters")
else:
    print("No returned second-rater form yet; skipped the inter-rater analysis.")
