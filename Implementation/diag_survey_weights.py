#!/usr/bin/env python3
"""Paper 1 sensitivity analysis: do the NHANES survey weights change the conclusions?

The main analysis treats the 37,079 participants as a simple sample. NHANES is a complex, multistage survey, and CDC
asks that national estimates use the examination (MEC) weights with the strata and primary sampling units (PSUs).
This script repeats the main estimates with those weights and compares them with the unweighted ones:
    1. CHD prevalence
    2. discrimination and calibration of the out-of-fold predictions of age alone, L2 logistic regression and XGBoost
       (the predictions come from the pipeline's own cells, so folds, models and seeds are those of the main analysis)
    3. age-adjusted odds ratios for every predictor

Weights (CDC guidance for combining cycles): nine cycles, 1999-2016. For 1999-2002 the four-year weight WTMEC4YR is
multiplied by 2/9; for later cycles WTMEC2YR is multiplied by 1/9. Uncertainty: 95% intervals from a Rao-Wu bootstrap
that resamples PSUs within strata (500 draws) for prevalence and model metrics, and cluster-robust (PSU) standard errors
for odds ratios. The study file holds only part of each cycle's adults, so the weighted estimates describe this sample
reweighted to the survey design and are not full national estimates.

Run:     python diag_survey_weights.py         (about 10 minutes, CPU only; or sbatch submit_diag_survey_weights.slurm)
Needs:   Dataset/cdc_nhanes/DEMO*.xpt (downloaded by diag_broader_outcome.py labels)
Outputs: outputs_v7/diagnostics/survey_weights/ (prevalence.csv, models.csv, associations.csv, weights_check.csv)
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MAIN = ROOT / "Outputs-Tables-Figures-Models" / "outputs_v7"
OUT = MAIN / "diagnostics" / "survey_weights"
CYCLES = dict(zip(range(1999, 2016, 2), ["", "_B", "_C", "_D", "_E", "_F", "_G", "_H", "_I"]))
MODELS = ["Age only (logistic)", "Logistic regression (L2)", "XGBoost"]
N_BOOT = 500
SEED = 2095


def design() -> pd.DataFrame:
    """SEQN, combined nine-cycle MEC weight, stratum and PSU from the public demographics files."""
    parts = []
    for year, suffix in CYCLES.items():
        d = pd.read_sas(ROOT / "Dataset" / "cdc_nhanes" / f"DEMO{suffix}_{year}.xpt").rename(columns=str.upper)
        w = d["WTMEC4YR"] * 2 / 9 if year <= 2001 else d["WTMEC2YR"] / 9
        parts.append(pd.DataFrame({"SEQN": d["SEQN"], "w": w, "stratum": d["SDMVSTRA"], "psu": d["SDMVPSU"]}))
    return pd.concat(parts, ignore_index=True)


def predictions():
    """Run the pipeline's data and benchmark cells for the three models; returns (SEQN, y, df, OOF, helpers)."""
    text = (HERE / "run_chd_v7.py").read_text()
    parts = re.split(r"^# %% \[Cell (\d+)\]\n", text, flags=re.M)
    c = dict(zip(map(int, parts[1::2]), parts[2::2]))
    setup, n = re.subn(r'"out_dir": [^\n]+', f'"out_dir": {str(OUT / "pipeline")!r},', c[3])
    assert n == 1
    loop = "for name, (kind, est) in model_zoo().items():\n"
    assert c[14].count(loop) == 1
    bench = c[14].replace(loop, "for name, (kind, est) in [(k, v) for k, v in model_zoo().items() if k in MODELS]:\n")
    g = {"__file__": str(HERE / "run_chd_v7.py"), "__name__": "survey_weights", "MODELS": MODELS}
    for src in (setup, c[5], bench):
        exec(compile(src, "run_chd_v7.py", "exec"), g)
    return g["ids"]["SEQN"].to_numpy(), np.asarray(g["y_all"]), g["df"], g["OOF"], g


def rao_wu(des: pd.DataFrame, rng) -> np.ndarray:
    """Bootstrap weight multipliers: n_h - 1 PSUs drawn with replacement in each stratum, rescaled by n_h / (n_h - 1)."""
    mult = np.zeros(len(des))
    for _, idx in des.groupby("stratum").groups.items():
        psus = des.loc[idx, "psu"]
        units = psus.unique()
        k = len(units)
        draws = pd.Series(rng.choice(units, k - 1)).value_counts()
        mult[des.index.get_indexer(idx)] = psus.map(draws).fillna(0).to_numpy() * k / (k - 1)
    return mult


def calibration(y, p, w=None):
    """Calibration slope and calibration-in-the-large on the logit scale, optionally weighted."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    vw = None if w is None else w / w.mean()
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), var_weights=vw).fit().params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp, var_weights=vw).fit().params[0]
    return slope, citl


def metrics(y, p, w=None) -> dict:
    """AUROC, calibration slope and calibration-in-the-large."""
    slope, citl = calibration(y, p, w)
    return {"AUROC": roc_auc_score(y, p, sample_weight=w), "Calibration slope": slope, "Calibration-in-the-large": citl}


def associations(df, g, w, groups) -> pd.DataFrame:
    """Age-adjusted OR per SD for every numeric predictor, unweighted and weighted (PSU cluster-robust intervals)."""
    rows = []
    age = (df["Age"] - df["Age"].mean()) / df["Age"].std()
    for c in g["NUM_FEATURES"]:
        if c == "Age":
            continue
        v = np.log1p(df[c]) if c in g["SKEWED"] else df[c]
        X = sm.add_constant(pd.DataFrame({"age": age, "x": (v - v.mean()) / v.std()}))
        ok = X.notna().all(axis=1).to_numpy()
        row = {"Variable": c}
        for label, kw in (("unweighted", {}), ("weighted", {"var_weights": w[ok] / w[ok].mean()})):
            fit = sm.GLM(df[g["TARGET"]][ok], X[ok], family=sm.families.Binomial(), **kw)
            fit = fit.fit(cov_type="cluster", cov_kwds={"groups": groups[ok]}) if kw else fit.fit()
            lo, hi = fit.conf_int().loc["x"]
            row |= {f"OR {label}": np.exp(fit.params["x"]), f"Lower {label}": np.exp(lo), f"Upper {label}": np.exp(hi)}
        rows.append(row)
    return pd.DataFrame(rows).set_index("Variable")


def main() -> None:
    """Compare weighted and unweighted estimates and save the tables."""
    OUT.mkdir(parents=True, exist_ok=True)
    seqn, y, df, oof, g = predictions()
    des = pd.DataFrame({"SEQN": seqn}).merge(design(), on="SEQN", how="left", validate="1:1")
    assert des["w"].notna().all() and des["stratum"].notna().all(), "participants without design variables"
    zero = int((des["w"] <= 0).sum())
    w = des["w"].to_numpy()
    groups = (des["stratum"].astype(int) * 10 + des["psu"].astype(int)).to_numpy()
    pd.Series({"participants": len(des), "zero MEC weight": zero, "strata": des["stratum"].nunique(),
               "PSUs": len(np.unique(groups)), "sum of weights": w.sum()}, name="value").to_csv(OUT / "weights_check.csv")
    keep = w > 0                                     # a zero weight means not examined: left out of weighted estimates

    pub = pd.read_csv(MAIN / "tables" / "04_benchmark_leaderboard.csv", index_col=0)
    rows = []
    for m in MODELS:
        un = metrics(y, oof[m])
        assert abs(un["AUROC"] - pub.loc[m, "AUROC"]) < 1e-6, f"{m}: predictions do not reproduce Table 2"
        rows.append({"Model": m, "Weighting": "unweighted", **un})
        rows.append({"Model": m, "Weighting": "weighted", **metrics(y[keep], oof[m][keep], w[keep])})
    res = pd.DataFrame(rows)

    rng = np.random.default_rng(SEED)
    d = des[keep].reset_index(drop=True)
    boot_prev, boot = [], {m: [] for m in MODELS}
    for _ in range(N_BOOT):
        wb = w[keep] * rao_wu(d, rng)
        boot_prev.append(np.average(y[keep], weights=wb))
        for m in MODELS:
            boot[m].append(list(metrics(y[keep], oof[m][keep], wb).values()))
    for m in MODELS:
        lo, hi = np.percentile(np.array(boot[m]), [2.5, 97.5], axis=0)
        i = res.index[(res["Model"] == m) & (res["Weighting"] == "weighted")][0]
        for j, k in enumerate(["AUROC", "Calibration slope", "Calibration-in-the-large"]):
            res.loc[i, f"{k} lower"], res.loc[i, f"{k} upper"] = lo[j], hi[j]
    res.to_csv(OUT / "models.csv", index=False)

    lo, hi = np.percentile(boot_prev, [2.5, 97.5])
    pd.DataFrame([{"Weighting": "unweighted", "Prevalence": y.mean()},
                  {"Weighting": "weighted", "Prevalence": np.average(y[keep], weights=w[keep]), "Lower": lo, "Upper": hi}]
                 ).to_csv(OUT / "prevalence.csv", index=False)

    assoc = associations(df.reset_index(drop=True).loc[keep].reset_index(drop=True), g, w[keep], groups[keep])
    pub_or = pd.read_csv(MAIN / "tables" / "08_age_adjusted_associations.csv").set_index("Variable")
    if zero == 0:                                   # same participants: the unweighted ORs must match Table/Figure 5
        gap = (assoc["OR unweighted"] - pub_or.loc[assoc.index, "OR"]).abs().max()
        assert gap < 1e-6, f"unweighted ORs differ from the published ones by {gap}"
    assoc.sort_values("OR unweighted").to_csv(OUT / "associations.csv")
    print(open(OUT / "weights_check.csv").read(), pd.read_csv(OUT / "prevalence.csv").round(4).to_string(),
          res.round(3).to_string(), assoc.sort_values("OR unweighted").round(2).head(8).to_string(), sep="\n\n")


if __name__ == "__main__":
    main()
