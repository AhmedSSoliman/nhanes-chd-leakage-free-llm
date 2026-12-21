#!/usr/bin/env python3
"""Paper 1 sensitivity analysis: does the outcome definition change the conclusions?

The outcome of the main analysis is NHANES item MCQ160C (ever told by a health professional that you had coronary heart
disease). Heart attack (MCQ160E) and angina (MCQ160D) are asked separately, so some controls report them.

Step 1, on a machine with internet access:   python diag_broader_outcome.py labels
    Downloads the public NHANES medical conditions (MCQ) and demographics (DEMO) files for 1999-2016, matches them to
    the study file on SEQN, checks the study labels, and writes Dataset/nhanes_related_outcomes.csv.
Step 2, one run per definition:              python diag_broader_outcome.py run {chd,broad,strict}
    chd     the study outcome; must reproduce the published tables
    broad   cases report CHD, heart attack or angina
    strict  cases as in the main analysis; controls who report heart attack or angina are removed
Step 3:                                      python diag_broader_outcome.py collect

Step 2 runs the pipeline's own cells (run_chd_v7.py) with only the outcome replaced, so preprocessing, folds, models and
seeds are those of the main analysis. NearMiss-2 keeps the same ratio of controls to cases.
Answers "refused" or "don't know" to the heart attack and angina items count as not reported.

Outputs: outputs_v7/diagnostics/broader_outcome/ (label_check.csv, <definition>/tables/, summary.csv, associations.csv)
"""
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = ROOT / "Dataset" / "nhanes_related_outcomes.csv"
MAIN = ROOT / "Outputs-Tables-Figures-Models" / "outputs_v7"
OUT = MAIN / "diagnostics" / "broader_outcome"
DEFINITIONS = ["chd", "broad", "strict"]
CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
CYCLES = dict(zip(range(1999, 2016, 2), ["", "_B", "_C", "_D", "_E", "_F", "_G", "_H", "_I"]))


def make_labels():
    """Match the study file to the CDC questionnaire files and save the CHD, heart attack and angina answers."""
    cache = ROOT / "Dataset" / "cdc_nhanes"
    cache.mkdir(exist_ok=True)
    parts = []
    for year, suffix in CYCLES.items():
        frames = {}
        for name in ("MCQ", "DEMO"):
            f = cache / f"{name}{suffix}_{year}.xpt"
            if not f.exists():
                urllib.request.urlretrieve(CDC.format(year=year, name=name + suffix), f)
            frames[name] = pd.read_sas(f).rename(columns=str.upper)
        parts.append(frames["DEMO"][["SEQN", "RIDAGEYR", "RIAGENDR"]].merge(
            frames["MCQ"][["SEQN", "MCQ160C", "MCQ160D", "MCQ160E"]], on="SEQN", how="left"))
    cdc = pd.concat(parts, ignore_index=True)
    study = pd.read_excel(ROOT / "Dataset" / "CoronaryHeartDisease.xlsx", sheet_name="CoroHeartDis")
    m = study[["SEQN", "Age", "Gender", "CoronaryHeartDisease"]].merge(cdc, on="SEQN", how="left", validate="1:1")
    chd, angina, mi = (m[c].round() == 1 for c in ("MCQ160C", "MCQ160D", "MCQ160E"))
    adults = cdc[cdc["RIDAGEYR"] >= 20]
    left_out = adults[~adults["SEQN"].isin(study["SEQN"])]
    answered = left_out["MCQ160C"].round().isin([1, 2])
    control = m["CoronaryHeartDisease"] == 0
    unsure = control & ~mi & ~angina & (~m["MCQ160D"].round().isin([1, 2]) | ~m["MCQ160E"].round().isin([1, 2]))
    check = pd.Series({
        "participants": len(m), "cases": int((~control).sum()),
        "label mismatches": int((chd.astype(int) != m["CoronaryHeartDisease"]).sum()),
        "age mismatches": int((m["Age"] != m["RIDAGEYR"]).sum()),
        "sex mismatches": int((m["Gender"] != m["RIAGENDR"]).sum()),
        "controls with heart attack": int((control & mi).sum()), "controls with angina": int((control & angina).sum()),
        "controls with either": int((control & (mi | angina)).sum()), "controls unsure of either": int(unsure.sum()),
        "adults in NHANES": len(adults), "adults left out": len(left_out),
        "CHD prevalence, study": chd.mean(),
        "CHD prevalence, left out": (left_out["MCQ160C"].round() == 1).sum() / answered.sum(),
        "mean age, study": m["RIDAGEYR"].mean(), "mean age, left out": left_out["RIDAGEYR"].mean()})
    assert check[["label mismatches", "age mismatches", "sex mismatches"]].sum() == 0, check
    OUT.mkdir(parents=True, exist_ok=True)
    check.rename("value").to_csv(OUT / "label_check.csv", index_label="item")
    pd.DataFrame({"SEQN": m["SEQN"], "CHD": chd.astype(int), "MI": mi.astype(int), "Angina": angina.astype(int)}).to_csv(
        LABELS, index=False)
    print(check.to_string())


def cells():
    """Source of run_chd_v7.py by cell number."""
    parts = re.split(r"^# %% \[Cell (\d+)\]\n", (HERE / "run_chd_v7.py").read_text(), flags=re.M)
    return dict(zip(map(int, parts[1::2]), parts[2::2]))


def replace_once(text, old, new):
    """Replace old, which must occur exactly once."""
    assert text.count(old) == 1, f"{old!r} found {text.count(old)} times in run_chd_v7.py"
    return text.replace(old, new)


def before(text, marker):
    """The part of a cell before its plotting code."""
    assert marker in text, marker
    return text[:text.index(marker)]


def run(kind):
    """Run the leakage audit, benchmark, associations and temporal validation with one outcome definition."""
    out = OUT / kind
    c = cells()
    setup, n = re.subn(r'"out_dir": [^\n]+', f'"out_dir": {str(out)!r},', c[3])
    assert n == 1

    def relabel(raw):
        """Swap the outcome column (and drop controls for the strict definition)."""
        lab = pd.read_csv(LABELS).set_index("SEQN").reindex(raw["SEQN"])
        assert lab.notna().all().all() and (lab["CHD"].values == raw["CoronaryHeartDisease"].values).all()
        related = (lab[["MI", "Angina"]].max(axis=1) == 1).values
        if kind == "broad":
            raw = raw.assign(CoronaryHeartDisease=np.where(related, 1, raw["CoronaryHeartDisease"]))
        elif kind == "strict":
            raw = raw[~(related & (raw["CoronaryHeartDisease"] == 0).values)].reset_index(drop=True)
        return raw

    g = {"__file__": str(HERE / "run_chd_v7.py"), "__name__": "broader_outcome", "relabel": relabel}
    data = replace_once(c[5], "raw = load_raw(CONFIG)\n", "raw = relabel(load_raw(CONFIG))\n")
    audit1 = replace_once(before(c[10], "print(f\"Variable most"), "{0: 1500}", "{0: round(1500 / 1508 * int(y_raw.sum()))}")
    audit2 = replace_once(before(c[12], "fig, ax = "), "{0: 1200}", "{0: round(1200 / 1206 * int(yb_tr.sum()))}")
    for src in (setup, data, audit1, audit2, c[14], c[15], before(c[26], "fig, axes = "),
                before(c[28], "    fig, axes = ") + "\n"):
        # the temporal cell ends inside an if block; cutting at the figure leaves complete statements
        exec(compile(src, "run_chd_v7.py", "exec"), g)
    assert Path(g["TAB"]) == out / "tables", g["TAB"]
    pd.Series({"n": len(g["y_all"]), "cases": int(g["y_all"].sum())}, name="value").to_csv(out / "tables" / "size.csv")


def collect():
    """Check that the study outcome reproduces the published tables, then put the three definitions side by side."""
    for name in ("03_protocol_comparison", "04_benchmark_leaderboard", "08_age_adjusted_associations",
                 "10b_temporal_validation"):
        keys = [0, 1] if name.startswith("08") else 0
        a, b = (pd.read_csv(d / "tables" / f"{name}.csv", index_col=keys).select_dtypes("number") for d in (MAIN, OUT / "chd"))
        gap = (a - b.reindex(a.index)).abs().max().max()
        print(f"{name}: largest difference from the published table {gap:.2g}")
        assert gap < 0.002, f"{name}: the study outcome does not reproduce the published table"
    rows, assoc = [], {}
    for kind in DEFINITIONS:
        t = lambda name, **k: pd.read_csv(OUT / kind / "tables" / f"{name}.csv", **k)
        size, proto = t("size", index_col=0)["value"], t("03_protocol_comparison", index_col=0)
        temp = t("10b_temporal_validation", index_col=0)
        for model, r in t("04_benchmark_leaderboard", index_col=0).iterrows():
            rows.append({"Definition": kind, "n": int(size["n"]), "Cases": int(size["cases"]), "Model": model, **r,
                         "Leaky AUROC": proto["AUROC"].iloc[0], "Leaky accuracy": proto["Accuracy"].iloc[0],
                         "Corrected AUROC": proto["AUROC"].iloc[1], "Corrected precision": proto["Precision"].iloc[1],
                         "Temporal AUROC": temp["AUROC"].get(model), "Temporal slope": temp["Calibration slope"].get(model)})
        assoc[kind] = t("08_age_adjusted_associations").set_index(["Variable", "Contrast"])[["OR", "Lower", "Upper"]]
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    pd.concat(assoc, axis=1).pipe(lambda d: d.set_axis([f"{b} {a}" for a, b in d.columns], axis=1)).to_csv(
        OUT / "associations.csv")
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "labels":
        make_labels()
    elif step == "run" and sys.argv[2:] and sys.argv[2] in DEFINITIONS:
        run(sys.argv[2])
    elif step == "collect":
        collect()
    else:
        sys.exit(__doc__)
