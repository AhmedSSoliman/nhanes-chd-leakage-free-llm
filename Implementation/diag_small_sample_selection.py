#!/usr/bin/env python3
"""Small-sample variable selection: do zero-data LLM rankings beat LASSO when labelled data are scarce?

Design (fixed before running):
  * Training sizes 50, 100, 250, 500, 1000, 2500 (20 stratified draws each, at least 5 cases) and the full
    training split (1 draw). Same 80/20 split, cleaning and preprocessing as run_chd_v7.py.
  * Rankings: data-driven ones are refitted on each draw (LASSO, univariate AUROC; LASSO ties among zero
    coefficients broken at random per draw). Fixed rankings come from 13b_feature_rankings_all.csv: the four
    LLM-Select rankings (names and units only), the analyst's clinical prior, and 5 random orderings.
  * Downstream: L2 logistic regression on the top-k variables (k = 4, 6, 10), fitted on the same draw,
    scored on the full natural-prevalence test split.
  * Whole-feature references on each draw: L2 logistic regression and LASSO (LogisticRegressionCV, L1) on all
    48 variables, and a hybrid LASSO whose per-variable penalty is scaled by the LLM consensus ranking
    (columns multiplied by a prior weight, equivalent to penalty 1/weight).
Outputs: outputs_v7/diagnostics/small_sample_selection_{runs,summary,paired}.csv
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = (HERE / "run_chd_v7.py").read_text()

# ---- reuse the pipeline's setup: imports, CONFIG, cleaning (up to y_all), preprocessors (Cell 14 definitions)
cut = SRC.index("y_all = df[TARGET].values")
setup = SRC[:SRC.index("\n", cut) + 1]
cells = dict(zip(*[iter(re.split(r"(?m)^# %% \[Cell (\d+)\]\n", SRC)[1:])] * 2))
c14 = cells["14"]
defs14 = c14[:c14.index("X_all = df[ALL_FEATURES]")]
g = {"__name__": "chd_setup", "__file__": str(HERE / "run_chd_v7.py")}   # lets the pipeline find the project folder
exec(compile(setup, "run_chd_v7_setup", "exec"), g)
exec(compile(defs14, "run_chd_v7_cell14", "exec"), g)

df, TARGET, SEED = g["df"], g["TARGET"], g["SEED"]
ALL, NUM, CAT = g["ALL_FEATURES"], g["NUM_FEATURES"], g["CAT_FEATURES"]
make_preprocessor, build_pipeline = g["make_preprocessor"], g["build_pipeline"]
CONFIG = g["CONFIG"]
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score

train_df, test_df = train_test_split(df, test_size=CONFIG["test_size"], stratify=df[TARGET], random_state=SEED)
y_te = test_df[TARGET].values
OUT = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7"
DIAG = Path(os.getenv("SS_OUT", str(OUT / "diagnostics")))
DIAG.mkdir(exist_ok=True)

SIZES = [50, 100, 250, 500, 1000, 2500]
REPEATS = int(os.getenv("SS_REPEATS", "20"))
KS = [4, 6, 10]

rank_all = pd.read_csv(OUT / "tables" / "13b_feature_rankings_all.csv", index_col=0)
assert set(rank_all.index) == set(ALL), "13b variables differ from the cleaned predictors"
LLM_COLS = [c for c in rank_all.columns if c.startswith("LLM-Select")]
FIXED = {c: rank_all[c].sort_values().index.tolist() for c in LLM_COLS + ["Clinical prior (analyst)"]}
_r = np.random.default_rng(SEED)
RANDOM = [[str(v) for v in _r.permutation(ALL)] for _ in range(5)]
consensus = rank_all[LLM_COLS].mean(axis=1)                     # mean LLM rank, 1 = most important
PRIOR_W = (len(ALL) + 1 - consensus) / len(ALL)                   # weight in (0, 1]; high = lightly penalised


def var_of(col):
    """Map a transformed column name (one-hot or scaled) back to its source variable."""
    for v in sorted(ALL, key=len, reverse=True):
        if col == v or col.startswith(v + "_") or col.endswith("__" + v) or ("__" + v + "_") in col:
            return v
    raise KeyError(col)


def draw(n, seed):
    """Stratified random sample of n training rows that always holds at least five cases."""
    if n >= len(train_df):
        return train_df
    sub, _ = train_test_split(train_df, train_size=n, stratify=train_df[TARGET], random_state=seed)
    if sub[TARGET].sum() < 5:
        extra = train_df[train_df[TARGET] == 1].drop(sub.index, errors="ignore").sample(5, random_state=seed)
        sub = pd.concat([sub.iloc[: n - 5], extra])
    return sub


def lasso_fit(Xt, y, seed):
    """Fit an L1 logistic regression with the penalty chosen by cross-validated AUROC."""
    cv = min(3, int(y.sum()))
    return LogisticRegressionCV(Cs=12, penalty="l1", solver="liblinear", cv=cv, scoring="roc_auc",
                                max_iter=5000, random_state=seed).fit(Xt, y)


def lasso_rank(sub, seed):
    """Rank variables by their largest absolute LASSO coefficient on this sample (random tie-break)."""
    prep = make_preprocessor("linear", NUM, CAT).fit(sub[ALL])
    Xt = pd.DataFrame(prep.transform(sub[ALL]), columns=[var_of(c) for c in prep.get_feature_names_out()])
    coef = pd.Series(np.abs(lasso_fit(Xt.values, sub[TARGET].values, seed).coef_[0]), index=Xt.columns)
    score = coef.groupby(level=0).max().reindex(ALL).fillna(0)
    tieb = pd.Series(np.random.default_rng(seed).random(len(ALL)), index=ALL)
    return sorted(ALL, key=lambda v: (-score[v], tieb[v]))


def univariate_rank(sub, seed):
    """Rank variables by how far their own AUROC on this sample is from 0.5."""
    y = sub[TARGET]
    sc = {}
    for c in ALL:
        x = sub[c] if c in NUM else sub[c].map(y.groupby(sub[c]).mean())
        ok = x.notna().values
        try:
            sc[c] = abs(roc_auc_score(y.values[ok], x.values[ok]) - 0.5)
        except ValueError:
            sc[c] = 0.0
    tieb = pd.Series(np.random.default_rng(seed).random(len(ALL)), index=ALL)
    return sorted(ALL, key=lambda v: (-sc[v], tieb[v]))


def topk_auc(sub, order, k):
    """Test AUROC of a logistic regression trained on this sample with the top k variables of a ranking."""
    feats = list(order[:k])
    num = [f for f in feats if f in NUM]; cat = [f for f in feats if f in CAT]
    pipe = build_pipeline("linear", LogisticRegression(max_iter=5000), num, cat).fit(sub[feats], sub[TARGET])
    return roc_auc_score(y_te, pipe.predict_proba(test_df[feats])[:, 1])


def whole_feature(sub, seed):
    """Test AUROC of models trained on all 48 variables of this sample (L2, LASSO, LASSO with LLM prior)."""
    prep = make_preprocessor("linear", NUM, CAT).fit(sub[ALL])
    names = [var_of(c) for c in prep.get_feature_names_out()]
    Xtr, Xte = prep.transform(sub[ALL]), prep.transform(test_df[ALL])
    y = sub[TARGET].values
    out = {}
    l2 = LogisticRegression(C=0.5, max_iter=5000).fit(Xtr, y)
    out["All 48, L2 logistic"] = roc_auc_score(y_te, l2.predict_proba(Xte)[:, 1])
    out["All 48, LASSO"] = roc_auc_score(y_te, lasso_fit(Xtr, y, seed).predict_proba(Xte)[:, 1])
    w = PRIOR_W.reindex(names).values
    hyb = lasso_fit(Xtr * w, y, seed)
    out["All 48, LASSO with LLM prior"] = roc_auc_score(y_te, hyb.predict_proba(Xte * w)[:, 1])
    return out


rows = []
t0 = time.time()
for n in SIZES + [len(train_df)]:
    reps = 1 if n >= len(train_df) else REPEATS
    for r in range(reps):
        seed = SEED + 1000 * r + n
        sub = draw(n, seed)
        orders = dict(FIXED)
        orders["LASSO (fitted on draw)"] = lasso_rank(sub, seed)
        orders["Univariate AUROC (fitted on draw)"] = univariate_rank(sub, seed)
        base = {"n_train": n, "repeat": r, "cases": int(sub[TARGET].sum())}
        for name, order in orders.items():
            for k in KS:
                rows.append({**base, "Method": name, "k": k, "AUROC": topk_auc(sub, order, k)})
        for k in KS:
            rows.append({**base, "Method": "Random (mean of 5)", "k": k,
                         "AUROC": float(np.mean([topk_auc(sub, o, k) for o in RANDOM]))})
        for name, auc in whole_feature(sub, seed).items():
            rows.append({**base, "Method": name, "k": 48, "AUROC": auc})
    print(f"n={n:>6}: done ({time.time() - t0:.0f}s)", flush=True)

runs = pd.DataFrame(rows)
runs.to_csv(DIAG / "small_sample_selection_runs.csv", index=False)

summ = (runs.groupby(["n_train", "k", "Method"])["AUROC"]
        .agg(mean="mean", sd="std", q025=lambda s: s.quantile(0.025), q975=lambda s: s.quantile(0.975), draws="size")
        .reset_index())
summ.to_csv(DIAG / "small_sample_selection_summary.csv", index=False)

# paired comparison with the LASSO ranking fitted on the same draw
piv = runs[runs["k"] < 48].pivot_table(index=["n_train", "repeat", "k"], columns="Method", values="AUROC")
piv["LLM-Select: mean of 4"] = piv[LLM_COLS].mean(axis=1)
paired = []
for m in LLM_COLS + ["LLM-Select: mean of 4", "Clinical prior (analyst)", "Univariate AUROC (fitted on draw)"]:
    d = (piv[m] - piv["LASSO (fitted on draw)"]).groupby(level=["n_train", "k"])
    paired.append(pd.DataFrame({"Method": m, "Mean difference vs LASSO": d.mean(),
                                "2.5%": d.quantile(0.025), "97.5%": d.quantile(0.975),
                                "Share of draws better than LASSO": d.apply(lambda s: (s > 0).mean())}))
wf = runs[runs["k"] == 48].pivot_table(index=["n_train", "repeat"], columns="Method", values="AUROC")
d = (wf["All 48, LASSO with LLM prior"] - wf["All 48, LASSO"]).groupby(level="n_train")
paired.append(pd.DataFrame({"Method": "All 48, LASSO with LLM prior", "Mean difference vs LASSO": d.mean(),
                            "2.5%": d.quantile(0.025), "97.5%": d.quantile(0.975),
                            "Share of draws better than LASSO": d.apply(lambda s: (s > 0).mean())})
              .assign(k=48).set_index("k", append=True))
paired = pd.concat(paired).reset_index()
paired.to_csv(DIAG / "small_sample_selection_paired.csv", index=False)
print(paired[paired["Method"].isin(["LLM-Select: mean of 4", "All 48, LASSO with LLM prior"])].round(3).to_string())
print(f"Finished in {time.time() - t0:.0f}s")
