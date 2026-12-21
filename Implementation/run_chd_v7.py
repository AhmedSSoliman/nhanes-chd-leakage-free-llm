#!/usr/bin/env python3
"""CHD v7 Leakage-Free ML & Non-Chinese Open-Weight LLM Benchmark Pipeline.

This script implements the complete end-to-end experimental pipeline for:
  - Paper 1: Leakage-free classical ML benchmarking, NearMiss-2 leakage audit,
    calibration, subgroup fairness, reverse causation, and temporal validation.
    (Note: Federated learning and hardware deployment are planned next-phase extensions.)
  - Paper 2 & Subsystems A-D: Baseline-anchored evaluation of four non-Chinese
    open-weight small LLMs (Phi-4-mini-instruct, Llama-3.2-3B-Instruct,
    MedGemma-4B-IT, Gemma-3-4B-IT) across:
      * Subsystem A: Tabular prediction (0/8/16/32-shot, verbalized vs P(Yes))
      * Subsystem B: Knowledge-driven variable selection (name/unit only)
      * Subsystem C: Causal critique of 21 observed NHANES associations
      * Subsystem D: Explanation faithfulness against TreeSHAP attributions
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CHD_LLM_ENGINE", "hf")
import matplotlib
matplotlib.use("Agg")

# %% [Cell 3]
# Imports, plotting style, helpers that save figures and tables, and the CONFIG dictionary that controls the whole
# run (data path, seed, folds, bootstrap draws, LLM panel). Change settings here, nowhere else.
import os, re, gc, json, time, hashlib, threading, warnings
from pathlib import Path

# Must be set before PyTorch initialises CUDA: reduces memory fragmentation when models are loaded and released in turn.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
display = lambda *a, **k: None; Markdown = lambda x: x

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             roc_curve, precision_recall_curve, accuracy_score,
                             precision_score, recall_score, f1_score, cohen_kappa_score)
from sklearn.calibration import calibration_curve
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import NearMiss, RandomUnderSampler
import shap


def load_xgboost():
    """Import XGBoost if its native library loads. Returns (module or None, status message).

    On macOS, XGBoost needs the OpenMP runtime (libomp.dylib). If it is missing, this function tries to
    preload a copy that ships inside the scikit-learn pip wheel. If that also fails, the notebook falls back
    to scikit-learn's histogram gradient boosting everywhere XGBoost would be used.
    """
    import sys, glob, ctypes, importlib
    if os.getenv("CHD_DISABLE_XGBOOST") == "1":
        return None, "disabled by the CHD_DISABLE_XGBOOST environment variable"

    def _import():
        """Import xgboost afresh, dropping any partly imported copy left by an earlier failed attempt."""
        for name in [m for m in sys.modules if m == "xgboost" or m.startswith("xgboost.")]:
            del sys.modules[name]
        return importlib.import_module("xgboost")

    try:
        return _import(), "loaded"
    except Exception as first_error:
        import sklearn
        candidates = (glob.glob(os.path.join(os.path.dirname(sklearn.__file__), ".dylibs", "libomp*.dylib"))
                      + glob.glob(os.path.join(sys.prefix, "lib", "libomp*.dylib")))
        for path in candidates:
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                return _import(), f"loaded after preloading {path}"
            except Exception:
                continue
        reason = str(first_error).strip().splitlines()[0]
        return None, f"could not be loaded ({reason})"


xgb, XGB_STATUS = load_xgboost()
XGB_OK = xgb is not None
GBM_NAME = "XGBoost" if XGB_OK else "Histogram gradient boosting"
print(f"XGBoost: {XGB_STATUS}")
print(f"Gradient boosting model used throughout: {GBM_NAME}")

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

# Project folder (the one holding Dataset/, Implementation/ and Outputs-Tables-Figures-Models/). It is found from this
# file's location, or from the working directory when the code runs in a notebook or is executed by a diag_* script,
# so the CHD folder can be moved or renamed without editing any path. Set CHD_ROOT to point somewhere else.
def _chd_root():
    """Return the CHD project folder: CHD_ROOT if set, else the nearest folder that contains Dataset/."""
    if os.getenv("CHD_ROOT"):
        return Path(os.environ["CHD_ROOT"]).resolve()
    starts = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    for start in starts + [Path.cwd().resolve()]:
        for d in [start, *start.parents]:
            if (d / "Dataset" / "CoronaryHeartDisease.xlsx").exists():
                return d
    raise FileNotFoundError("CHD project folder not found: run from inside it or set CHD_ROOT")


CHD_ROOT = _chd_root()

CONFIG = {
    "data_path": str(CHD_ROOT / "Dataset" / "CoronaryHeartDisease.xlsx"),
    "sheet": "CoroHeartDis",
    "target": "CoronaryHeartDisease",
    "id_columns": ["SEQN"],          # identifiers: never used as predictors
    "seed": 2095,
    "n_folds": 5,
    "n_boot": 1000,
    "test_size": 0.20,
    "out_dir": str(CHD_ROOT / "Outputs-Tables-Figures-Models" / "outputs_v7"),
    "sample_sizes": [100, 250, 500, 1000, 2500, 5000, 10000],
    "sample_repeats": 5,
    "topk_grid": [2, 4, 6, 8, 10, 15, 20],
    "temporal": {"enabled": True, "train_fraction_of_cycles": 0.7},
    "save": {"refit_on_all_data": False},   # also save classical models refitted on all participants
    # Resume: path to an outputs_*.zip from an earlier run. Its LLM response cache is restored before any model
    # loads, so only prompts not yet answered are sent to the models.
    "resume_archive": None,
    "llm": {
        "engine": os.getenv("CHD_LLM_ENGINE", "auto"),   # auto | vllm | hf | ollama | none
        # Open-weight model panel. Only models with enabled=True are run, one at a time.
        "models": [
            # Non-Chinese open-weight small LLM panel (3.2B to 4B parameters).
            {"name": "Phi-4-mini-instruct", "hf_id": "microsoft/Phi-4-mini-instruct", "ollama_tag": "phi4-mini",
             "size": "small", "enabled": True, "params_b": 3.8, "quant": "auto", "chat_kwargs": {}},
            {"name": "Llama-3.2-3B-Instruct", "hf_id": "unsloth/Llama-3.2-3B-Instruct", "ollama_tag": "llama3.2:3b",
             "size": "small", "enabled": True, "params_b": 3.2, "quant": "auto", "chat_kwargs": {}},
            {"name": "MedGemma-4B-IT", "hf_id": "unsloth/medgemma-4b-it", "ollama_tag": "medgemma:4b",
             "size": "small", "enabled": True, "params_b": 4.0, "quant": "auto", "chat_kwargs": {}},
            {"name": "Gemma-3-4B-IT", "hf_id": "unsloth/gemma-3-4b-it", "ollama_tag": "gemma3:4b",
             "size": "small", "enabled": True, "params_b": 4.0, "quant": "auto", "chat_kwargs": {}},
        ],
        # Model used to extract claims from every explanation in Experiment D (kept fixed across generators).
        "extractor": "Phi-4-mini-instruct",
        "ollama_url": os.getenv("OLLAMA_URL", "http://localhost:11434"),
        "max_model_len": 32768,
        "gpu_memory_utilization": 0.88,
        "tensor_parallel_size": 1,
        "hf_batch_size": 2,
        "max_new_tokens": 400,
        "score_modes": ["verbalized", "yes_no"],   # stated probability and P(Yes) from token probabilities
        "cache_path": str(CHD_ROOT / "Outputs-Tables-Figures-Models" / "outputs_v7" / "llm_cache.jsonl"),
        "eval_mode": "enriched",   # "enriched": 100 cases + 300 controls from the test split; "full_test": whole test split
        "eval_cases": 100,
        "eval_controls": 300,
        "few_shot_k": [0, 8, 16, 32],
        "n_explain_patients": 40,
    },
}

SEED = CONFIG["seed"]
TARGET = CONFIG["target"]
OUT = Path(CONFIG["out_dir"]); FIG = OUT / "figures"; TAB = OUT / "tables"

if CONFIG.get("resume_archive"):
    import zipfile
    _cache = Path(CONFIG["llm"]["cache_path"])
    with zipfile.ZipFile(CONFIG["resume_archive"]) as z:
        if "llm_cache.jsonl" in z.namelist():
            _cache.parent.mkdir(parents=True, exist_ok=True)
            _old = z.read("llm_cache.jsonl")
            _have = _cache.read_bytes() if _cache.exists() else b""
            _cache.write_bytes(_have + (b"" if _have.endswith(b"\n") or not _have else b"\n") + _old)
            print(f"Restored {_old.count(chr(10).encode()):,} cached LLM responses from {CONFIG['resume_archive']}")
for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)
np.random.seed(SEED)

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"case": "#C0392B", "control": "#2E86C1", "selected": "#E67E22", "neutral": "#7F8C8D"}
RESULTS = {}


def save_fig(fig, name):
    """Save a matplotlib figure as a 300-DPI PNG in the figures output directory and close it to free memory."""
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.show()


def save_table(df, name, show=True, round_=3):
    """Export a pandas DataFrame to CSV in the tables output directory with optional index retention."""
    df.to_csv(TAB / f"{name}.csv")
    if show:
        display(df.round(round_) if isinstance(df, pd.DataFrame) else df)
    return df


def plain_log_ticks(ax, axis="y"):
    """Label a log axis with plain numbers (1, 2, 5, 10, ...) instead of scientific notation."""
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "125" else "")
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_formatter(fmt); target.set_minor_formatter(fmt)

# %% [Cell 5]
# Load the NHANES workbook, add survey cycle from SEQN, apply the documented corrections (red-cell index labels,
# duplicate cholesterol column, recodes), label every variable with a readable name and unit, and define the
# predictor lists. Output: df (one row per adult) and the cleaning log.
# Known variables: column -> (readable label, unit)
DATA_DICT = {
    "Age": ("Age", "years"),
    "Gender": ("Sex", ""),
    "Ratio-Family-Income-Poverty": ("Family income to poverty ratio", ""),
    "X60-sec-pulse": ("Resting pulse", "beats/min"),
    "Systolic": ("Systolic blood pressure", "mmHg"),
    "Diastolic": ("Diastolic blood pressure", "mmHg"),
    "Weight": ("Weight", "kg"),
    "Height": ("Height", "cm"),
    "Body-Mass-Index": ("Body mass index", "kg/m2"),
    "White-Blood-Cells": ("White blood cell count", "x10^3/uL"),
    "Lymphocyte": ("Lymphocytes", "%"),
    "Monocyte": ("Monocytes", "%"),
    "Eosinophils": ("Eosinophils", "%"),
    "Basophils": ("Basophils", "%"),
    "Segmented-Neutrophils": ("Segmented neutrophils", "%"),
    "Red-Blood-Cells": ("Red blood cell count", "x10^6/uL"),
    "Hemoglobin": ("Hemoglobin", "g/dL"),
    "Hematocrit": ("Hematocrit", "%"),
    "Mean-Cell-Vol": ("Mean corpuscular volume", "fL"),
    "MCH": ("Mean corpuscular hemoglobin", "pg"),
    "MCHC": ("Mean corpuscular hemoglobin concentration", "g/dL"),
    "Platelet-count": ("Platelet count", "x10^3/uL"),
    "Mean-Platelet-Vol": ("Mean platelet volume", "fL"),
    "Red-Cell-Distribution-Width": ("Red cell distribution width", "%"),
    "Total-Cholesterol": ("Total cholesterol", "mmol/L"),
    "HDL": ("HDL cholesterol", "mmol/L"),
    "Triglycerides": ("Triglycerides", "mmol/L"),
    "Glucose": ("Serum glucose", "mmol/L"),
    "Glycohemoglobin": ("Glycohemoglobin (HbA1c)", "%"),
    "GGT": ("Gamma-glutamyl transferase", "U/L"),
    "LDH": ("Lactate dehydrogenase", "U/L"),
    "ALT": ("Alanine aminotransferase", "U/L"),
    "AST": ("Aspartate aminotransferase", "U/L"),
    "ALP": ("Alkaline phosphatase", "U/L"),
    "Diabetes": ("Ever told by a doctor they have diabetes", ""),
    "Blood-Rel-Diabetes": ("Close blood relative with diabetes", ""),
    "Blood-Rel-Stroke": ("Close blood relative with stroke", ""),
    "Vigorous-work": ("Does vigorous work activity", ""),
    "Moderate-work": ("Does moderate work activity", ""),
    "Health-Insurance": ("Has health insurance", ""),
    "Income-Band": ("Annual family income band", ""),
    "Survey-Cycle": ("NHANES survey cycle", ""),
}

# Chemistry variables reported in SI or conventional units: (label, [(unit, low, high) for the median])
UNIT_RULES = {
    "Creatinine": ("Serum creatinine", [("umol/L", 30, 200), ("mg/dL", 0.3, 2.5)]),
    "Uric.Acid": ("Uric acid", [("umol/L", 150, 600), ("mg/dL", 2, 10)]),
    "Albumin": ("Albumin", [("g/L", 25, 60), ("g/dL", 2.5, 6)]),
    "Protein": ("Total protein", [("g/L", 50, 95), ("g/dL", 5, 9.5)]),
    "Iron": ("Serum iron", [("umol/L", 3, 45), ("ug/dL", 20, 250)]),
    "Phosphorus": ("Phosphorus", [("mmol/L", 0.6, 2.2), ("mg/dL", 2, 7)]),
    "Bilirubin": ("Total bilirubin", [("umol/L", 3, 40), ("mg/dL", 0.1, 2.5)]),
}

RECODES = {
    "Diabetes": {1: "yes", 2: "no", 3: "borderline"},
    "Blood-Rel-Diabetes": {1: "yes", 2: "no"},
    "Blood-Rel-Stroke": {1: "yes", 2: "no"},
    "Vigorous-work": {1: "yes", 2: "no", 3: "unable"},
    "Moderate-work": {1: "yes", 2: "no", 3: "unable"},
    "Health-Insurance": {1: "yes", 2: "no", 7: "unknown", 9: "unknown"},
}
# Labels avoid "<", ">" and "[" because XGBoost rejects them in feature names
INCOME_BANDS = {1: "under 20k", 2: "under 20k", 3: "under 20k", 4: "under 20k",
                5: "20-45k", 6: "20-45k", 7: "20-45k", 8: "45-75k", 9: "45-75k", 10: "45-75k",
                11: "75k and over", 14: "75k and over", 15: "75k and over"}
# NHANES respondent sequence number ranges by survey cycle (continuous NHANES).
# Verify against the NHANES documentation for the cycles in your file.
SEQN_CYCLES = [(1, 9965, "1999-2000"), (9966, 21004, "2001-2002"), (21005, 31126, "2003-2004"),
               (31127, 41474, "2005-2006"), (41475, 51623, "2007-2008"), (51624, 62160, "2009-2010"),
               (62161, 71916, "2011-2012"), (73557, 83731, "2013-2014"), (83732, 93702, "2015-2016"),
               (93703, 102956, "2017-2018")]


def load_raw(cfg):
    """Load the raw NHANES Coronary Heart Disease Excel sheet specified in CONFIG."""
    return pd.read_excel(cfg["data_path"], sheet_name=cfg["sheet"])


def seqn_to_cycle(seqn):
    """Map each NHANES participant sequence number (SEQN) to its corresponding two-year survey cycle."""
    for lo, hi, name in SEQN_CYCLES:
        if lo <= seqn <= hi:
            return name
    return "other"


def clean_data(raw):
    """Apply the documented corrections. Returns (clean dataframe, cleaning log, id dataframe)."""
    df, log = raw.copy(), []
    if {"Mean-Cell-Hgb-Conc.", "Mean-cell-Hemoglobin"} <= set(df.columns):
        m_conc, m_hgb = df["Mean-Cell-Hgb-Conc."].mean(), df["Mean-cell-Hemoglobin"].mean()
        swap = m_conc < m_hgb
        df = df.rename(columns={"Mean-Cell-Hgb-Conc.": "MCH" if swap else "MCHC",
                                "Mean-cell-Hemoglobin": "MCHC" if swap else "MCH"})
        log.append(("Relabel", f"Red cell index labels {'swapped' if swap else 'kept'} "
                               f"(means {m_conc:.1f} and {m_hgb:.1f})"))
    if {"Cholesterol", "Total-Cholesterol"} <= set(df.columns):
        r = df[["Cholesterol", "Total-Cholesterol"]].corr().iloc[0, 1]
        df = df.drop(columns="Cholesterol")
        log.append(("Drop duplicate", f"'Cholesterol' removed (r = {r:.3f} with 'Total-Cholesterol')"))
    for col, mapping in RECODES.items():
        if col in df:
            df[col] = df[col].map(mapping)
            log.append(("Recode", f"{col}: {mapping}"))
    if "Annual-Family-Income" in df:
        df["Income-Band"] = df["Annual-Family-Income"].map(INCOME_BANDS)
        df = df.drop(columns="Annual-Family-Income")
        log.append(("Recode", "Annual-Family-Income codes -> 4 bands (code 11 overlaps 14 and 15)"))
    if "Gender" in df and set(df["Gender"].dropna().unique()) <= {1, 2}:
        df["Gender"] = df["Gender"].map({1: "male", 2: "female"})
        log.append(("Recode", "Gender: {1: 'male', 2: 'female'} (NHANES coding)"))
    ids = pd.DataFrame(index=df.index)
    for col in CONFIG["id_columns"]:
        if col in df:
            ids[col] = df[col]
            df = df.drop(columns=col)
            log.append(("Exclude identifier", f"'{col}' removed from predictors"))
    if "SEQN" in ids:
        ids["Survey-Cycle"] = ids["SEQN"].apply(seqn_to_cycle)
        log.append(("Derive", "Survey cycle derived from SEQN ranges (used for temporal validation only)"))
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        log.append(("Missing values", f"{n_missing} missing cells after recoding (rows kept; handled by the models)"))
    return df, pd.DataFrame(log, columns=["Step", "Detail"]), ids


def complete_dictionary(df, features):
    """Give every predictor a readable label and unit, inferring SI or conventional units where needed."""
    added = []
    for c in features:
        if c in DATA_DICT:
            continue
        if c in UNIT_RULES:
            label, rules = UNIT_RULES[c]
            med = df[c].median()
            unit = next((u for u, lo, hi in rules if lo <= med <= hi), "")
            DATA_DICT[c] = (label, unit)
        else:
            DATA_DICT[c] = (c.replace("-", " ").replace(".", " ").replace("_", " ").strip().capitalize(), "")
        added.append((c, *DATA_DICT[c]))
    return pd.DataFrame(added, columns=["Column", "Label", "Unit"])


raw = load_raw(CONFIG)
df, cleaning_log, ids = clean_data(raw)

is_num = pd.api.types.is_numeric_dtype
CAT_FEATURES = [c for c in list(RECODES) + ["Income-Band", "Gender"] if c in df and not is_num(df[c])]
NUM_FEATURES = [c for c in df.columns if c not in CAT_FEATURES + [TARGET]]
ALL_FEATURES = NUM_FEATURES + CAT_FEATURES
SKEWED = [c for c in NUM_FEATURES if df[c].min() >= 0 and df[c].skew() > 2]
y_all = df[TARGET].values
dict_additions = complete_dictionary(df, ALL_FEATURES)

print(f"Rows: {len(df):,}   Predictors: {len(ALL_FEATURES)} ({len(NUM_FEATURES)} numeric, {len(CAT_FEATURES)} categorical)")
print(f"CHD cases: {y_all.sum():,} ({y_all.mean():.2%})")
print(f"Right-skewed numeric predictors (log-transformed for linear models): {SKEWED}")
save_table(cleaning_log.set_index("Step"), "00_cleaning_log")
if len(dict_additions):
    header_ = "Labels and units added automatically (check against the codebook):"
    print(header_); save_table(dict_additions.set_index("Column"), "00b_dictionary_additions")

# %% [Cell 7]
# Table 1: cases against controls, median (IQR) for numeric predictors and % for categorical ones.
def table_one(df, num, cat, target):
    """Generate a Table 1 cohort summary comparing CHD cases and controls across numeric (median/IQR) and categorical (%) predictors."""
    rows = []
    g0, g1 = df[df[target] == 0], df[df[target] == 1]
    for c in num:
        smd = (g1[c].mean() - g0[c].mean()) / np.sqrt((g1[c].var() + g0[c].var()) / 2)
        f = lambda s: f"{s.median():.2f} [{s.quantile(.25):.2f}, {s.quantile(.75):.2f}]"
        rows.append((DATA_DICT[c][0], DATA_DICT[c][1], f(g0[c]), f(g1[c]), smd))
    for c in cat:
        for lvl in sorted(df[c].unique()):
            p0, p1 = (g0[c] == lvl).mean(), (g1[c] == lvl).mean()
            smd = (p1 - p0) / np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2 + 1e-12)
            rows.append((f"{DATA_DICT[c][0]} = {lvl}", "%", f"{100*p0:.1f}", f"{100*p1:.1f}", smd))
    out = pd.DataFrame(rows, columns=["Variable", "Unit", f"Controls (n={len(g0):,})",
                                      f"Cases (n={len(g1):,})", "SMD"])
    return out.set_index("Variable")

t1 = table_one(df, NUM_FEATURES, CAT_FEATURES, TARGET)
save_table(t1.sort_values("SMD", key=np.abs, ascending=False), "01_table_one")

# %% [Cell 8]
# Distributions of key predictors in cases and controls (descriptive figure only, not used by any model).
show_vars = [v for v in ["Age", "Total-Cholesterol", "HDL", "Triglycerides", "Glycohemoglobin", "Systolic",
                         "X60-sec-pulse", "Body-Mass-Index", "Red-Cell-Distribution-Width", "Creatinine", "GGT",
                         "White-Blood-Cells"] if v in df][:12]
fig, axes = plt.subplots(3, 4, figsize=(15, 10))
for ax, v in zip(axes.ravel(), show_vars):
    plot_df = df[[v, TARGET]].assign(Group=np.where(df[TARGET] == 1, "CHD", "No CHD"))
    sns.boxplot(data=plot_df, x="Group", y=v, ax=ax, showfliers=False, order=["No CHD", "CHD"],
                palette=[COLORS["control"], COLORS["case"]], width=0.5)
    if v in SKEWED:
        ax.set_yscale("log")
        plain_log_ticks(ax)
    ax.set_title(f"{DATA_DICT[v][0]}", fontsize=10)
    ax.set_xlabel(""); ax.set_ylabel(DATA_DICT[v][1])
fig.suptitle("Figure 1. Key predictors by CHD status (outliers hidden; log scale for skewed variables)", y=1.01)
fig.tight_layout()
save_fig(fig, "fig01_predictors_by_status")

# %% [Cell 10]
# Leakage audit, part 1. Reproduce the published shortcut: NearMiss-2 undersampling on the WHOLE dataset before
# splitting. Shows which variable it distorts most; this is what inflated earlier results.
X_raw = raw.drop(columns=[TARGET] + [c for c in CONFIG["id_columns"] if c in raw])
y_raw = raw[TARGET]
X_raw_num = X_raw.select_dtypes("number")
X_raw_num = X_raw_num.fillna(X_raw_num.median())   # NearMiss cannot handle missing values
nm = NearMiss(sampling_strategy={0: 1500}, version=2)
X_nm, y_nm = nm.fit_resample(X_raw_num, y_raw)

corr_full = pd.concat([X_raw_num, y_raw], axis=1).corr()[TARGET].drop(TARGET)
corr_nm = pd.concat([X_nm, y_nm.rename(TARGET)], axis=1).corr()[TARGET].drop(TARGET)
distortion = (corr_nm - corr_full).abs().sort_values(ascending=False)
worst = distortion.index[0]           # the variable NearMiss distorts most in this file
print(f"Variable most distorted by NearMiss-2 in this file: {worst} "
      f"(correlation with CHD {corr_full[worst]:.3f} in the full data, {corr_nm[worst]:.3f} after resampling)")

dist = pd.concat([
    pd.DataFrame({worst: raw.loc[raw[TARGET] == 0, worst], "Group": "All controls"}),
    pd.DataFrame({worst: X_nm.loc[y_nm.values == 0, worst].values, "Group": "NearMiss-2 controls"}),
    pd.DataFrame({worst: raw.loc[raw[TARGET] == 1, worst], "Group": "Cases"}),
])
save_table(dist.groupby("Group")[worst].describe()[["mean", "25%", "50%", "75%"]], "02_nearmiss_most_distorted")

corr_cmp = pd.DataFrame({"Full data": corr_full, "After NearMiss-2": corr_nm}).reindex(distortion.index)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1, 1.3]})
order = ["All controls", "NearMiss-2 controls", "Cases"]
sns.boxplot(data=dist, x="Group", y=worst, order=order, showfliers=False, ax=axes[0],
            palette=[COLORS["control"], COLORS["selected"], COLORS["case"]], width=0.5)
axes[0].set_xlabel(""); axes[0].set_ylabel(worst)
axes[0].set_title(f"A. Controls kept by NearMiss-2 differ on {worst}")
top = corr_cmp.head(12).iloc[::-1]
yy = np.arange(len(top))
axes[1].barh(yy + 0.2, top["After NearMiss-2"], 0.4, color=COLORS["selected"], label="After NearMiss-2")
axes[1].barh(yy - 0.2, top["Full data"], 0.4, color=COLORS["neutral"], label="Full data")
axes[1].set_yticks(yy); axes[1].set_yticklabels(top.index, fontsize=8)
axes[1].axvline(0, color="black", lw=0.8)
axes[1].set_xlabel("Pearson correlation with CHD")
axes[1].set_title("B. The twelve correlations most distorted by resampling")
axes[1].legend(loc="lower right")
fig.suptitle("Figure 2. NearMiss-2 applied before splitting distorts the predictors it selects on", y=1.02)
fig.tight_layout()
save_fig(fig, "fig02_nearmiss_artifact")
RESULTS["nearmiss_most_distorted"] = {"variable": worst, "corr_full": float(corr_full[worst]), "corr_nearmiss": float(corr_nm[worst])}

# %% [Cell 12]
# Leakage audit, part 2. The same random forest under four protocols, from resample-then-split (leaky) to
# resampling inside training folds only, tested at natural prevalence. Output: 03_protocol_comparison.
def threshold_metrics(y, p, thr=0.5):
    """Compute classification metrics (accuracy, precision, recall, F1, specificity) at a fixed probability threshold."""
    yhat = (p >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, yhat), "Precision": precision_score(y, yhat, zero_division=0),
            "Recall": recall_score(y, yhat), "F1": f1_score(y, yhat),
            "AUROC": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
            "AUPRC": average_precision_score(y, p) if len(np.unique(p)) > 1 else y.mean()}

rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
proto = {}

# (a) Original: NearMiss on all data, then 80/20 split, balanced test set
Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(X_nm, y_nm, test_size=0.2, random_state=42)
proto["Original protocol (resample, then split)"] = threshold_metrics(
    ya_te.values, clone(rf).fit(Xa_tr, ya_tr).predict_proba(Xa_te)[:, 1])

# (b) and (c): split the natural data first, test on untouched natural-prevalence data
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X_raw_num, y_raw, test_size=0.2, stratify=y_raw, random_state=42)
Xb_nm, yb_nm = NearMiss(sampling_strategy={0: 1200}, version=2).fit_resample(Xb_tr, yb_tr)
proto["NearMiss-2 on training data only, natural test"] = threshold_metrics(
    yb_te.values, clone(rf).fit(Xb_nm, yb_nm).predict_proba(Xb_te)[:, 1])
proto["No resampling, natural test"] = threshold_metrics(
    yb_te.values, clone(rf).fit(Xb_tr, yb_tr).predict_proba(Xb_te)[:, 1])
proto["Predict 'no CHD' for everyone, natural test"] = threshold_metrics(
    yb_te.values, np.zeros(len(yb_te)))

proto_df = save_table(pd.DataFrame(proto).T, "03_protocol_comparison")

fig, ax = plt.subplots(figsize=(13, 4.5))
proto_df[["Accuracy", "Precision", "Recall", "AUROC", "AUPRC"]].plot.bar(ax=ax, width=0.8, colormap="tab10")
ax.set_xticklabels(["Original\n(resample, then split)", "NearMiss on train only\n(natural test)",
                    "No resampling\n(natural test)", "Predict all negative\n(natural test)"], rotation=0)
ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
ax.set_title("Figure 3. The same random forest under four evaluation protocols", pad=35)
save_fig(fig, "fig03_protocol_comparison")
RESULTS["original_accuracy"] = proto_df.iloc[0]["Accuracy"]
RESULTS["nearmiss_natural_precision"] = proto_df.iloc[1]["Precision"]

# %% [Cell 14]
# Leakage-free benchmark. Preprocessing is fitted inside each training fold (imputation, log transform, scaling,
# one-hot), seven model families are compared on the same five folds, and out-of-fold predictions are kept in OOF.
def make_preprocessor(kind, num, cat):
    """'linear': impute, log1p on skewed variables, scale; one-hot. 'tree': impute numerics; one-hot. All fitted in fold."""
    from sklearn.impute import SimpleImputer
    ohe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    if kind == "linear":
        skew = [c for c in num if c in SKEWED]
        rest = [c for c in num if c not in SKEWED]
        steps = []
        if skew:
            steps.append(("skew", Pipeline([("imp", SimpleImputer(strategy="median")),
                                            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                            ("sc", StandardScaler())]), skew))
        if rest:
            steps.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), rest))
    else:
        steps = [("num", SimpleImputer(strategy="median"), num)] if num else []
    if cat:
        steps.append(("cat", ohe, cat))
    return ColumnTransformer(steps, verbose_feature_names_out=False)


SPW = float((y_all == 0).sum() / y_all.sum())   # negatives per positive, for class weighting


def make_gbm(n_estimators=500, min_child_weight=5, class_weighted=False):
    """The notebook's gradient boosting model: XGBoost if available, else histogram GBM with matched settings."""
    if XGB_OK:
        return xgb.XGBClassifier(n_estimators=n_estimators, learning_rate=0.03, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=min_child_weight, eval_metric="logloss",
                                 scale_pos_weight=SPW if class_weighted else 1.0, tree_method="hist",
                                 n_jobs=-1, random_state=SEED)
    return HistGradientBoostingClassifier(max_iter=n_estimators, learning_rate=0.03, max_depth=4, max_features=0.8,
                                          min_samples_leaf=20 if min_child_weight >= 5 else 3, l2_regularization=1.0,
                                          class_weight="balanced" if class_weighted else None,
                                          early_stopping=False, random_state=SEED)


def model_zoo():
    """Each entry: name -> (preprocessing kind, estimator)."""
    zoo = {
        "Logistic regression (L2)": ("linear", LogisticRegression(C=1.0, max_iter=5000)),
        "LASSO logistic regression": ("linear", LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=5000)),
        "Random forest": ("tree", RandomForestClassifier(n_estimators=400, min_samples_leaf=10, max_features="sqrt",
                                                         n_jobs=-1, random_state=SEED)),
        "Histogram gradient boosting": ("tree", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15,
                                                                               l2_regularization=1.0, max_iter=400,
                                                                               random_state=SEED)),
        "Multilayer perceptron": ("linear", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                                                          max_iter=300, random_state=SEED)),
    }
    if XGB_OK:
        zoo["XGBoost"] = ("tree", make_gbm())
    return zoo


def build_pipeline(kind, estimator, num=None, cat=None, sampler=None):
    """Construct a leak-free scikit-learn Pipeline combining a feature preprocessor with a classifier estimator."""
    num = NUM_FEATURES if num is None else num
    cat = CAT_FEATURES if cat is None else cat
    steps = [("prep", make_preprocessor(kind, num, cat))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", estimator))
    return ImbPipeline(steps) if sampler is not None else Pipeline(steps)


FOLDS = list(StratifiedKFold(CONFIG["n_folds"], shuffle=True, random_state=SEED).split(df[ALL_FEATURES], y_all))


def oof_predict(pipe, X, y, folds=FOLDS):
    """Out-of-fold predicted probabilities using a fixed fold assignment."""
    p = np.zeros(len(y))
    for tr, va in folds:
        m = clone(pipe).fit(X.iloc[tr], y[tr])
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def calibration_stats(y, p):
    """Calibration slope and calibration-in-the-large on the logit scale."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return slope, citl


def bootstrap_ci(y, p, fn, n_boot=CONFIG["n_boot"], seed=SEED):
    """Estimate non-parametric bootstrap percentile confidence intervals for a scalar evaluation metric."""
    rng = np.random.default_rng(seed)
    idx1, idx0 = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):   # stratified bootstrap keeps the number of cases fixed
        b = np.concatenate([rng.choice(idx1, len(idx1)), rng.choice(idx0, len(idx0))])
        vals.append(fn(y[b], p[b]))
    return np.percentile(vals, [2.5, 97.5])


def evaluate(y, p, n_boot=CONFIG["n_boot"]):
    """Compute discrimination (AUROC, AUPRC), calibration (Brier score, intercept, slope), and bootstrap 95% CIs for a predictor."""
    auc_lo, auc_hi = bootstrap_ci(y, p, roc_auc_score, n_boot)
    ap_lo, ap_hi = bootstrap_ci(y, p, average_precision_score, n_boot)
    slope, citl = calibration_stats(y, p)
    return {"AUROC": roc_auc_score(y, p), "AUROC 95% CI": f"{auc_lo:.3f}-{auc_hi:.3f}",
            "AUPRC": average_precision_score(y, p), "AUPRC 95% CI": f"{ap_lo:.3f}-{ap_hi:.3f}",
            "Brier": brier_score_loss(y, p), "Calibration slope": slope, "Calibration-in-the-large": citl}


X_all = df[ALL_FEATURES]
OOF = {}
t0 = time.time()
OOF["Age only (logistic)"] = oof_predict(build_pipeline("linear", LogisticRegression(max_iter=5000), ["Age"], []),
                                         X_all, y_all)
for name, (kind, est) in model_zoo().items():
    OOF[name] = oof_predict(build_pipeline(kind, est), X_all, y_all)
    print(f"{name:<32s} AUROC {roc_auc_score(y_all, OOF[name]):.3f}   ({time.time()-t0:.0f}s elapsed)")

# %% [Cell 15]
# Benchmark leaderboard with bootstrap 95% intervals for AUROC and AUPRC, plus Brier score and calibration.
leaderboard = pd.DataFrame({m: evaluate(y_all, p) for m, p in OOF.items()}).T
leaderboard = leaderboard.sort_values("AUROC", ascending=False)
save_table(leaderboard, "04_benchmark_leaderboard")
RESULTS["leaderboard"] = leaderboard[["AUROC", "AUPRC", "Brier"]].astype(float).round(3).to_dict("index")

# %% [Cell 16]
# ROC and precision-recall curves of the out-of-fold predictions.
def plot_roc_pr(oof, y, title, name, highlight=None):
    """Plot side-by-side ROC and Precision-Recall curves comparing out-of-fold predictions across models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    cmap = plt.get_cmap("tab10")
    for i, (m, p) in enumerate(oof.items()):
        lw = 2.4 if (highlight and m in highlight) else 1.3
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, lw=lw, color=cmap(i % 10), label=f"{m} ({roc_auc_score(y, p):.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, lw=lw, color=cmap(i % 10), label=f"{m} ({average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].axhline(y.mean(), color="k", ls="--", lw=0.8, label=f"Prevalence ({y.mean():.3f})")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="A. ROC curves (AUROC)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="B. Precision-recall curves (AUPRC)")
    for ax in axes:
        ax.legend(fontsize=7.5, loc="lower right" if ax is axes[0] else "upper right")
    fig.suptitle(title, y=1.01)
    fig.tight_layout()
    save_fig(fig, name)

plot_roc_pr(OOF, y_all, "Figure 4. Out-of-fold discrimination under leakage-free 5-fold cross-validation",
            "fig04_roc_pr_benchmark", highlight=[GBM_NAME, "Logistic regression (L2)"])

# %% [Cell 20]
# Class-imbalance strategies (none, class weighting, random undersampling, NearMiss-2), each applied inside the
# training folds only, so their effect on discrimination and calibration is measured honestly.
# Each strategy: (sampler or None, whether to use class weighting)
strategies = {
    "None": (None, False),
    "Class weighting": (None, True),
    "Random undersampling (1:1)": (RandomUnderSampler(random_state=SEED), False),
    "NearMiss-2 (1:1), in fold": (NearMiss(version=2), False),
}
base_models = {
    "Logistic regression (L2)": ("linear", lambda w: LogisticRegression(max_iter=5000,
                                                                        class_weight="balanced" if w else None)),
    GBM_NAME: ("tree", lambda w: make_gbm(class_weighted=w)),
}

imb_rows, OOF_IMB = [], {}
for sname, (sampler, weighted) in strategies.items():
    for mname, (kind, make) in base_models.items():
        pipe = build_pipeline(kind, make(weighted), sampler=clone(sampler) if sampler is not None else None)
        p = oof_predict(pipe, X_all, y_all)
        OOF_IMB[(mname, sname)] = p
        slope, citl = calibration_stats(y_all, p)
        imb_rows.append({"Model": mname, "Strategy": sname, "AUROC": roc_auc_score(y_all, p),
                         "AUPRC": average_precision_score(y_all, p), "Brier": brier_score_loss(y_all, p),
                         "Mean predicted risk": p.mean(), "Observed prevalence": y_all.mean(),
                         "Calibration slope": slope, "Calibration-in-the-large": citl})
imb_df = save_table(pd.DataFrame(imb_rows).set_index(["Model", "Strategy"]), "06_imbalance_strategies")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
plot_imb = imb_df.reset_index()
for ax, metric in zip(axes, ["AUROC", "AUPRC", "Mean predicted risk"]):
    sns.barplot(data=plot_imb, x="Strategy", y=metric, hue="Model", ax=ax, palette="Set2")
    if metric == "Mean predicted risk":
        ax.axhline(y_all.mean(), color="k", ls="--", lw=1, label="Observed prevalence")
    ax.set_xticklabels(["None", "Weighting", "Random\nundersample", "NearMiss-2"], fontsize=8)
    ax.set_xlabel(""); ax.set_title(metric)
    ax.legend(fontsize=7)
fig.suptitle("Figure 5. Resampling leaves discrimination unchanged or worse, and it distorts predicted risk", y=1.02)
fig.tight_layout()
save_fig(fig, "fig05_imbalance_strategies")

# %% [Cell 22]
# Calibration curves and decision-curve analysis (net benefit across risk thresholds) for the leading models.
def net_benefit(y, p, thresholds):
    """Compute Decision Curve Analysis (DCA) net clinical benefit across a grid of risk thresholds."""
    n = len(y)
    out = []
    for t in thresholds:
        pred = p >= t
        tp, fp = np.sum(pred & (y == 1)), np.sum(pred & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)

calib_models = {"Logistic regression (L2)": OOF["Logistic regression (L2)"], GBM_NAME: OOF[GBM_NAME],
                "Random forest": OOF["Random forest"],
                f"{GBM_NAME} + random undersampling": OOF_IMB[(GBM_NAME, "Random undersampling (1:1)")]}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for i, (m, p) in enumerate(calib_models.items()):
    frac, mean_pred = calibration_curve(y_all, p, n_bins=10, strategy="quantile")
    axes[0].plot(mean_pred, frac, "o-", ms=4, label=m)
lim = 0.6
axes[0].plot([0, lim], [0, lim], "k--", lw=0.8)
axes[0].set(xlim=(0, lim), ylim=(0, lim), xlabel="Mean predicted risk", ylabel="Observed proportion with CHD",
            title="A. Reliability diagram (deciles of predicted risk)")
axes[0].legend(fontsize=8)

thr = np.linspace(0.01, 0.40, 60)
for m, p in calib_models.items():
    axes[1].plot(thr, net_benefit(y_all, p, thr), label=m)
treat_all = y_all.mean() - (1 - y_all.mean()) * thr / (1 - thr)
axes[1].plot(thr, treat_all, color="gray", ls=":", label="Treat all")
axes[1].axhline(0, color="k", lw=0.8, label="Treat none")
axes[1].set(ylim=(-0.01, y_all.mean() + 0.005), xlabel="Risk threshold", ylabel="Net benefit",
            title="B. Decision curve analysis")
axes[1].legend(fontsize=8)
fig.suptitle("Figure 6. Calibration and clinical net benefit of out-of-fold predictions", y=1.01)
fig.tight_layout()
save_fig(fig, "fig06_calibration_dca")

# %% [Cell 24]
# Performance by subgroup (age, income to poverty ratio, health insurance, diabetes and, when coded as text, sex)
# with intervals and observed/expected ratios.
subgroups = {
    "Age": pd.cut(df["Age"], [0, 44, 64, 120], labels=["<45", "45-64", ">=65"]),
    "Income to poverty ratio": pd.cut(df["Ratio-Family-Income-Poverty"], [-1, 1.3, 3.5, 10],
                                      labels=["<1.3", "1.3-3.5", ">=3.5"], right=False),
    "Health insurance": df["Health-Insurance"],
    "Diabetes": df["Diabetes"],
}
if "Gender" in df and not pd.api.types.is_numeric_dtype(df["Gender"]):
    subgroups["Sex"] = df["Gender"]

def subgroup_table(p, model_name):
    """Evaluate model discrimination and calibration stratified across demographic and clinical subgroups."""
    rows = []
    for gname, gser in subgroups.items():
        for lvl in gser.dropna().unique():
            m = (gser == lvl).values
            yy, pp = y_all[m], p[m]
            if yy.sum() < 10 or (1 - yy).sum() < 10:
                continue
            lo, hi = bootstrap_ci(yy, pp, roc_auc_score, n_boot=300)
            rows.append({"Model": model_name, "Grouping": gname, "Subgroup": str(lvl), "n": int(m.sum()),
                         "Cases": int(yy.sum()), "Prevalence": yy.mean(), "AUROC": roc_auc_score(yy, pp),
                         "AUROC lo": lo, "AUROC hi": hi, "AUPRC": average_precision_score(yy, pp),
                         "O/E": yy.sum() / pp.sum()})
    return pd.DataFrame(rows)

sub_df = pd.concat([subgroup_table(OOF[GBM_NAME], GBM_NAME),
                    subgroup_table(OOF["Logistic regression (L2)"], "Logistic regression (L2)")])
save_table(sub_df.set_index(["Model", "Grouping", "Subgroup"]), "07_subgroup_performance")

fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, metric in zip(axes, ["AUROC", "O/E"]):
    for j, (mname, g) in enumerate(sub_df.groupby("Model", sort=False)):
        labels = (g["Grouping"] + ": " + g["Subgroup"]).values
        ypos = np.arange(len(g)) + (j - 0.5) * 0.3
        if metric == "AUROC":
            ax.errorbar(g["AUROC"], ypos, xerr=[g["AUROC"] - g["AUROC lo"], g["AUROC hi"] - g["AUROC"]],
                        fmt="o", ms=5, capsize=2, label=mname)
            ax.axvline(roc_auc_score(y_all, OOF[mname]), ls=":", lw=1, color=f"C{j}")
        else:
            ax.plot(g["O/E"], ypos, "o", ms=6, label=mname)
            ax.axvline(1, color="k", lw=0.8)
    ax.set_yticks(np.arange(len(labels))); ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("A. AUROC by subgroup (dotted: overall)" if metric == "AUROC" else "B. Observed / expected cases")
    ax.legend(fontsize=8)
fig.suptitle("Figure 7. Subgroup discrimination and calibration", y=1.01)
fig.tight_layout()
save_fig(fig, "fig07_subgroups")

# %% [Cell 26]
# Age-adjusted odds ratio of CHD for every predictor. Inverse associations (e.g. lower cholesterol in cases) are
# flagged as likely reverse causation from treatment after diagnosis. These ORs feed the causal-critique items.
def age_adjusted_associations(df):
    """Fit age-adjusted logistic regression models for each predictor to quantify odds ratios and detect reverse-causation signatures."""
    rows = []
    age_z = (df["Age"] - df["Age"].mean()) / df["Age"].std()
    for c in NUM_FEATURES:
        if c == "Age":
            continue
        v = np.log1p(df[c]) if c in SKEWED else df[c]
        z = (v - v.mean()) / v.std()
        fit = sm.Logit(df[TARGET], sm.add_constant(pd.DataFrame({"age": age_z, "x": z})), missing="drop").fit(disp=0)
        lo, hi = fit.conf_int().loc["x"]
        rows.append({"Variable": c, "Contrast": "per SD" + (" (log scale)" if c in SKEWED else ""),
                     "OR": np.exp(fit.params["x"]), "Lower": np.exp(lo), "Upper": np.exp(hi), "p": fit.pvalues["x"]})
    fit = sm.Logit(df[TARGET], sm.add_constant(age_z.rename("age")), missing="drop").fit(disp=0)
    rows.append({"Variable": "Age", "Contrast": "per SD (unadjusted)", "OR": np.exp(fit.params["age"]),
                 "Lower": np.exp(fit.conf_int().loc["age"][0]), "Upper": np.exp(fit.conf_int().loc["age"][1]),
                 "p": fit.pvalues["age"]})
    ref = {"Diabetes": "no", "Blood-Rel-Diabetes": "no", "Blood-Rel-Stroke": "no", "Vigorous-work": "yes",
           "Moderate-work": "yes", "Health-Insurance": "no", "Income-Band": "75k and over", "Gender": "female"}
    for c, r in ref.items():
        if c not in df or pd.api.types.is_numeric_dtype(df[c]) or r not in set(df[c].dropna()):
            continue
        dummies = pd.get_dummies(df[c], prefix=c, dtype=float).drop(columns=f"{c}_{r}")
        fit = sm.Logit(df[TARGET], sm.add_constant(pd.concat([age_z.rename("age"), dummies], axis=1)), missing="drop").fit(disp=0)
        for col in dummies.columns:
            lo, hi = fit.conf_int().loc[col]
            rows.append({"Variable": c, "Contrast": f"{col.split('_', 1)[1]} vs {r}", "OR": np.exp(fit.params[col]),
                         "Lower": np.exp(lo), "Upper": np.exp(hi), "p": fit.pvalues[col]})
    return pd.DataFrame(rows)

assoc = age_adjusted_associations(df)
save_table(assoc.set_index(["Variable", "Contrast"]).sort_values("OR"), "08_age_adjusted_associations")

fig, axes = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1.1, 1]})
a = assoc[assoc["Variable"] != "Age"].sort_values("OR").reset_index(drop=True)
lab = a["Variable"] + " (" + a["Contrast"] + ")"
col = np.where(a["Upper"] < 1, COLORS["control"], np.where(a["Lower"] > 1, COLORS["case"], COLORS["neutral"]))
axes[0].errorbar(a["OR"], np.arange(len(a)), xerr=[a["OR"] - a["Lower"], a["Upper"] - a["OR"]], fmt="none",
                 ecolor="gray", lw=1)
axes[0].scatter(a["OR"], np.arange(len(a)), c=col, s=25, zorder=3)
axes[0].axvline(1, color="k", lw=0.8); axes[0].set_xscale("log"); plain_log_ticks(axes[0], axis="x")
axes[0].set_yticks(np.arange(len(a))); axes[0].set_yticklabels(lab, fontsize=7.5)
axes[0].set_xlabel("Age-adjusted odds ratio (log scale)")
axes[0].set_title("A. Age-adjusted associations with prevalent CHD")

lip = df.assign(AgeBand=pd.cut(df["Age"], [19, 39, 49, 59, 69, 79, 90],
                               labels=["20-39", "40-49", "50-59", "60-69", "70-79", "80+"]),
                Status=np.where(df[TARGET] == 1, "CHD", "No CHD"))
inner = axes[1].inset_axes([0, 0.53, 1, 0.42]); inner2 = axes[1].inset_axes([0, 0.0, 1, 0.42])
axes[1].axis("off")
for ax_, v in [(inner, "Total-Cholesterol"), (inner2, "X60-sec-pulse")]:
    sns.pointplot(data=lip, x="AgeBand", y=v, hue="Status", estimator=np.median, errorbar=("pi", 50),
                  dodge=0.3, palette={"No CHD": COLORS["control"], "CHD": COLORS["case"]}, ax=ax_, markersize=4)
    ax_.set_xlabel("Age band" if v == "X60-sec-pulse" else "")
    ax_.set_ylabel(f"{DATA_DICT[v][0]} ({DATA_DICT[v][1]})")
    ax_.legend(fontsize=8, loc="best")
inner.set_title("B. Median (IQR) by age band and CHD status")
fig.suptitle("Figure 8. Lower cholesterol, pulse and blood pressure among cases run opposite to known causal "
             "effects,\nconsistent with treatment after diagnosis (reverse causation)", y=1.02)
save_fig(fig, "fig08_associations_reverse_causation")

# %% [Cell 28]
# Temporal validation: train on earlier survey cycles, test on later ones, to check stability over time.
if CONFIG["temporal"]["enabled"] and "Survey-Cycle" in ids:
    cyc = ids["Survey-Cycle"]
    cycles = sorted([c for c in cyc.unique() if c != "other"])
    by_cycle = pd.DataFrame({"n": cyc.value_counts(), "cases": df.groupby(cyc)[TARGET].sum()}).reindex(cycles)
    by_cycle["prevalence"] = by_cycle["cases"] / by_cycle["n"]
    save_table(by_cycle, "10a_cycles")
    n_train_cycles = max(1, int(round(len(cycles) * CONFIG["temporal"]["train_fraction_of_cycles"])))
    train_cycles, test_cycles = cycles[:n_train_cycles], cycles[n_train_cycles:]
    print(f"Training cycles: {train_cycles}\nTest cycles:     {test_cycles}")
    tr_m, te_m = cyc.isin(train_cycles).values, cyc.isin(test_cycles).values
    temporal_rows, TEMP_PRED = [], {}
    for mname, make in {"Logistic regression (L2)": lambda: build_pipeline("linear", LogisticRegression(max_iter=5000)),
                        GBM_NAME: lambda: build_pipeline("tree", make_gbm())}.items():
        m = make().fit(df.loc[tr_m, ALL_FEATURES], y_all[tr_m])
        p = m.predict_proba(df.loc[te_m, ALL_FEATURES])[:, 1]
        TEMP_PRED[mname] = p
        temporal_rows.append({"Model": mname, "Train n": int(tr_m.sum()), "Test n": int(te_m.sum()),
                              **evaluate(y_all[te_m], p, n_boot=300)})
    temporal_df = save_table(pd.DataFrame(temporal_rows).set_index("Model"), "10b_temporal_validation")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(by_cycle.index, 100 * by_cycle["prevalence"],
                color=[COLORS["control"] if c in train_cycles else COLORS["selected"] for c in by_cycle.index])
    axes[0].set_ylabel("CHD prevalence (%)"); axes[0].set_title("A. Prevalence by cycle (blue: training, orange: test)")
    axes[0].tick_params(axis="x", rotation=45)
    for mname, p in TEMP_PRED.items():
        frac, mean_pred = calibration_curve(y_all[te_m], p, n_bins=10, strategy="quantile")
        axes[1].plot(mean_pred, frac, "o-", ms=4, label=mname)
    axes[1].plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    axes[1].set(xlim=(0, 0.6), ylim=(0, 0.6), xlabel="Mean predicted risk", ylabel="Observed proportion",
                title="B. Calibration on the later cycles")
    axes[1].legend(fontsize=8)
    fig.suptitle("Figure 9. Temporal validation: trained on earlier cycles, tested on later cycles", y=1.02)
    fig.tight_layout(); save_fig(fig, "fig09_temporal_validation")
    RESULTS["temporal"] = temporal_df[["AUROC", "AUPRC", "Calibration slope", "Calibration-in-the-large"]].astype(float).round(3).to_dict("index")
else:
    print("Section 9 skipped: no SEQN column, so survey cycles cannot be derived.")

# %% [Cell 30]
# LLM infrastructure: choose a local inference engine, cache every response on disk (so reruns reuse answers),
# load one open-weight model at a time, and turn a participant record into text.
def detect_engine(requested):
    """Pick an available local inference engine."""
    def has(mod):
        """Return True if the module can be imported."""
        try:
            __import__(mod); return True
        except Exception:
            return False
    cuda = False
    if has("torch"):
        import torch
        cuda = torch.cuda.is_available()
    ollama_ok = False
    if requested in ("auto", "ollama"):
        try:
            import requests
            ollama_ok = requests.get(f"{CONFIG['llm']['ollama_url']}/api/tags", timeout=2).ok
        except Exception:
            ollama_ok = False
    if requested == "none":
        return "none", "disabled in CONFIG"
    if requested == "vllm":
        return ("vllm", "requested") if has("vllm") and cuda else ("none", "vllm requested but vllm or a CUDA GPU is missing")
    if requested == "hf":
        return ("hf", "requested") if has("transformers") and has("torch") else ("none", "transformers or torch missing")
    if requested == "ollama":
        return ("ollama", "requested") if ollama_ok else ("none", "no Ollama server reachable")
    if has("vllm") and cuda:
        return "vllm", "auto: vLLM with CUDA GPU"
    if has("transformers") and cuda:
        return "hf", "auto: Transformers with CUDA GPU"
    if ollama_ok:
        return "ollama", "auto: local Ollama server"
    return "none", "no GPU engine or Ollama server found"


class ResponseCache:
    """Thread-safe on-disk cache shared by all models."""
    def __init__(self, path):
        """Initialize the component with its configuration, state, or backing inference engine."""
        self.path, self._lock, self.data = Path(path), threading.Lock(), {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    rec = json.loads(line); self.data[rec["key"]] = rec["value"]
                except Exception:
                    pass

    @staticmethod
    def key(*parts):
        """Compute a deterministic SHA-256 cache key from the prompt and model parameters."""
        return hashlib.sha256("||".join(map(str, parts)).encode()).hexdigest()

    def get(self, k):
        """Retrieve a previously cached LLM response by its SHA-256 key, or return None on cache miss."""
        return self.data.get(k)

    def put(self, k, value, meta=None):
        """Persist a new LLM response to both the in-memory dictionary and the append-only JSONL cache file."""
        with self._lock:
            self.data[k] = value
            with self.path.open("a") as f:
                f.write(json.dumps({"key": k, "value": value, **(meta or {})}) + "\n")


CACHE = ResponseCache(CONFIG["llm"]["cache_path"])


def strip_thinking(text):
    """Remove any <think>...</think> reasoning blocks emitted by chat models before parsing final answers."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


LLM_PRECISION = {}   # model name -> precision actually used (recorded in the LLM manifest)


def choose_precision(spec):
    """'bf16'/'fp16' when the GPU has room for full-precision weights, otherwise '4bit' (needs bitsandbytes).

    quant='auto' (default) decides from GPU memory: weights need about 2 bytes per parameter plus working memory.
    quant='4bit' forces 4-bit loading; quant='full' forces full precision. If bitsandbytes is missing, 4-bit
    falls back to full precision with a warning instead of failing.
    """
    import importlib.util, torch
    half = "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp16"
    want = spec.get("quant", "auto")
    if want == "auto":
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
        want = "full" if gb >= 2.2 * spec.get("params_b", 8) + 6 else "4bit"
    if want == "4bit" and importlib.util.find_spec("bitsandbytes") is None:
        warnings.warn(f"{spec['name']}: bitsandbytes is not installed, loading in {half} instead of 4-bit.")
        want = "full"
    return "4bit" if want == "4bit" else half


class OpenLLM:
    """One open-weight model on one local engine, with cached generation and Yes/No scoring."""

    def __init__(self, spec, engine, cfg=CONFIG["llm"]):
        """Initialize the component with its configuration, state, or backing inference engine."""
        self.spec, self.engine, self.cfg, self.name = spec, engine, cfg, spec["name"]
        self._model = self._tok = self._llm = None
        t0 = time.time()
        if engine == "vllm":
            from vllm import LLM
            kw = dict(model=spec["hf_id"], max_model_len=cfg["max_model_len"], seed=SEED,
                      gpu_memory_utilization=cfg["gpu_memory_utilization"], tensor_parallel_size=cfg["tensor_parallel_size"])
            self.precision = LLM_PRECISION[self.name] = choose_precision(spec)
            if self.precision == "4bit":
                kw.update(quantization="bitsandbytes")
                try:   # older vLLM versions also need load_format for in-flight 4-bit loading
                    self._llm = LLM(**kw, load_format="bitsandbytes")
                except (TypeError, ValueError):
                    self._llm = LLM(**kw)
            else:
                self._llm = LLM(**kw)
        elif engine == "hf":
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self._tok = AutoTokenizer.from_pretrained(spec["hf_id"])
            self._tok.padding_side = "left"
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self.precision = LLM_PRECISION[self.name] = choose_precision(spec)
            half = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
            qcfg = None
            if self.precision == "4bit":
                from transformers import BitsAndBytesConfig
                qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=half)
            self._model = AutoModelForCausalLM.from_pretrained(spec["hf_id"], device_map="auto", quantization_config=qcfg,
                                                               torch_dtype=half)
            self._model.eval()
        elif engine == "ollama":
            if not spec.get("ollama_tag"):
                raise ValueError(f"{self.name} has no Ollama tag")
            import requests
            self._session = requests.Session()
        else:
            raise ValueError(f"Unknown engine {engine}")
        print(f"Loaded {self.name} on {engine} ({getattr(self, 'precision', 'server default')}) in {time.time() - t0:.0f}s")

    # ---------- prompt rendering ----------
    def _messages(self, system, prompt):
        """Wrap a system prompt and user prompt into the standard chat-message list format."""
        return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]

    def _render(self, system, prompt):
        """Apply the tokenizer chat template to format chat messages into a single model input string."""
        return self._tok.apply_chat_template(self._messages(system, prompt), tokenize=False, add_generation_prompt=True,
                                             **self.spec.get("chat_kwargs", {}))

    # ---------- free text generation ----------
    def generate(self, prompts, system="", max_tokens=None, desc=""):
        """Generate deterministic text completions for a batch of prompts, using the on-disk response cache."""
        max_tokens = max_tokens or self.cfg["max_new_tokens"]
        keys = [CACHE.key(self.name, "gen", system, p, max_tokens) for p in prompts]
        todo = [i for i, k in enumerate(keys) if CACHE.get(k) is None]
        t0 = time.time()
        if todo:
            outs = self._generate_raw([prompts[i] for i in todo], system, max_tokens)
            for i, o in zip(todo, outs):
                CACHE.put(keys[i], o, {"model": self.name, "mode": "gen"})
        print(f"{self.name} | {desc}: {len(prompts)} prompts ({len(todo)} new) in {time.time() - t0:.0f}s")
        return [strip_thinking(CACHE.get(k)) for k in keys]

    def _generate_raw(self, prompts, system, max_tokens):
        """Run batched greedy decoding directly on the underlying local inference engine (HuggingFace, vLLM, or Ollama)."""
        if self.engine == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=SEED)
            res = self._llm.chat([self._messages(system, p) for p in prompts], sp, use_tqdm=False,
                                 chat_template_kwargs=self.spec.get("chat_kwargs") or None)
            return [r.outputs[0].text for r in res]
        if self.engine == "hf":
            import torch
            texts = [self._render(system, p) for p in prompts]
            order = np.argsort([len(t) for t in texts])
            out = [None] * len(texts)
            bs = self.cfg["hf_batch_size"]
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                enc = self._tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(self._model.device)
                with torch.no_grad():
                    gen = self._model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                               pad_token_id=self._tok.pad_token_id)
                for j, i in enumerate(idx):
                    out[i] = self._tok.decode(gen[j, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            return out
        if self.engine == "ollama":
            res = []
            for p in prompts:
                r = self._session.post(f"{self.cfg['ollama_url']}/api/chat", timeout=600,
                                       json={"model": self.spec["ollama_tag"], "messages": self._messages(system, p), "stream": False,
                                             "think": False, "options": {"temperature": 0, "seed": SEED, "num_predict": max_tokens}})
                r.raise_for_status(); res.append(r.json()["message"]["content"])
            return res

    # ---------- P(Yes) at the first answer token ----------
    def yes_probability(self, prompts, system="", desc=""):
        """Compute the normalized next-token probability P(Yes) / (P(Yes) + P(No)) for a batch of prompts, with caching."""
        if self.engine == "ollama":
            return np.full(len(prompts), np.nan)
        keys = [CACHE.key(self.name, "yesno", system, p) for p in prompts]
        todo = [i for i, k in enumerate(keys) if CACHE.get(k) is None]
        t0 = time.time()
        if todo:
            vals = self._yes_raw([prompts[i] for i in todo], system)
            for i, v in zip(todo, vals):
                CACHE.put(keys[i], None if np.isnan(v) else float(v), {"model": self.name, "mode": "yesno"})
        print(f"{self.name} | {desc}: {len(prompts)} prompts ({len(todo)} new) in {time.time() - t0:.0f}s")
        return np.array([np.nan if CACHE.get(k) is None else CACHE.get(k) for k in keys], dtype=float)

    def _yes_raw(self, prompts, system):
        """Extract next-token logits for Yes/No tokens from a single forward pass of the local inference engine."""
        def share(pairs):  # pairs of (token text, probability)
            """P(Yes) / (P(Yes) + P(No)) from (token, probability) pairs; NaN if neither answer is among them."""
            y = sum(p for t, p in pairs if t.strip().lower() in ("yes", "y"))
            n = sum(p for t, p in pairs if t.strip().lower() in ("no", "n"))
            return y / (y + n) if (y + n) > 0 else np.nan
        if self.engine == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
            res = self._llm.chat([self._messages(system, p) for p in prompts], sp, use_tqdm=False,
                                 chat_template_kwargs=self.spec.get("chat_kwargs") or None)
            out = []
            for r in res:
                lp = r.outputs[0].logprobs[0] if r.outputs[0].logprobs else {}
                out.append(share([(v.decoded_token or "", float(np.exp(v.logprob))) for v in lp.values()]))
            return out
        if self.engine == "hf":
            import torch
            texts = [self._render(system, p) for p in prompts]
            cand = {}
            for w in ["Yes", " Yes", "yes", " yes", "No", " No", "no", " no"]:
                ids_ = self._tok.encode(w, add_special_tokens=False)
                if ids_:
                    cand[ids_[0]] = w
            cid = torch.tensor(list(cand))
            out = [None] * len(texts)
            order = np.argsort([len(t) for t in texts])
            bs = self.cfg["hf_batch_size"]
            for s in range(0, len(order), bs):
                idx = order[s:s + bs]
                enc = self._tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(self._model.device)
                with torch.no_grad():   # keep only the last position's logits: full logits for long prompts exhaust memory
                    try:
                        res = self._model(**enc, logits_to_keep=1)
                    except TypeError:
                        res = self._model(**enc, num_logits_to_keep=1)
                    logits = res.logits[:, -1, :].float()
                del enc, res
                probs = torch.softmax(logits, dim=-1)[:, cid.to(logits.device)].cpu().numpy()
                for j, i in enumerate(idx):
                    out[i] = share([(cand[int(t)], float(p)) for t, p in zip(cid, probs[j])])
            return out

    def close(self):
        """Release GPU memory, delete model/tokenizer references, and invoke garbage collection and CUDA cache cleanup."""
        self._model = self._llm = self._tok = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def parse_json(text, key=None):
    """Return the last JSON object in the text (optionally the last one containing `key`)."""
    text = strip_thinking(text)
    found = None
    for m in re.finditer(r"\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", text, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if key is None or key in obj:
            found = obj
    return found or {}


def parse_claims(text):
    """Every {"variable", "direction"} object in an extractor's answer, in order.

    Reads the requested {"claims": [...]} as well as a bare list, a single object, or a list cut off at the token
    limit. Requiring the outer "claims" key discarded valid lists and scored those explanations as having no claims.
    """
    found = []
    for m in re.finditer(r"\{[^{}]*\}", strip_thinking(text)):
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if "variable" in obj:
            found.append(obj)
    return found


def fmt_value(v):
    """Format a numeric or categorical feature value into a clean, human-readable string for LLM prompts."""
    if isinstance(v, str):
        return v
    if pd.isna(v):
        return "not recorded"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"


def serialize_patient(row, features=ALL_FEATURES):
    """Convert a single participant row into a structured clinical vignette listing predictor labels, values, and units."""
    lines = []
    for c in features:
        label, unit = DATA_DICT[c]
        lines.append(f"- {label}: {fmt_value(row[c])}{(' ' + unit) if unit and not isinstance(row[c], str) else ''}")
    return "\n".join(lines)


ENGINE, engine_msg = detect_engine(CONFIG["llm"]["engine"])
MODEL_SPECS = [m for m in CONFIG["llm"]["models"] if m["enabled"]]
LLM_AVAILABLE = ENGINE != "none" and len(MODEL_SPECS) > 0
print(f"LLM engine: {ENGINE} ({engine_msg})")
print("Models enabled:", ", ".join(m["name"] for m in MODEL_SPECS) or "none")
print("\nExample serialization of one participant:\n")
print(serialize_patient(df.iloc[0]))


def make_llm(spec):
    """Factory used by every experiment; replaced in tests by a stand-in."""
    return OpenLLM(spec, ENGINE)

# %% [Cell 32]
# Fixed split for all LLM experiments: an 80/20 train/test split and a 400-person evaluation set drawn from the
# test split (100 cases, 300 controls). Every LLM and classical comparison uses these same participants.
train_df, test_df = train_test_split(df, test_size=CONFIG["test_size"], stratify=df[TARGET], random_state=SEED)
_rng = np.random.default_rng(SEED)
eval_idx = np.concatenate([
    _rng.choice(test_df.index[test_df[TARGET] == 1], CONFIG["llm"]["eval_cases"], replace=False),
    _rng.choice(test_df.index[test_df[TARGET] == 0], CONFIG["llm"]["eval_controls"], replace=False)])
eval_df = test_df.loc[eval_idx]
if CONFIG["llm"]["eval_mode"] == "full_test":
    eval_df = test_df   # natural prevalence: every model scored on the whole test split
print(f"Training split: {len(train_df):,} ({train_df[TARGET].sum()} cases)   "
      f"Test split: {len(test_df):,} ({test_df[TARGET].sum()} cases)   "
      f"Shared evaluation set ({CONFIG['llm']['eval_mode']}): {len(eval_df):,} ({eval_df[TARGET].sum()} cases)")

# %% [Cell 33]
# Prompts for the four LLM experiments (prediction, variable selection, causal critique, explanation) and the
# parsers that read a probability, an importance score or a category from the model's reply.
PRED_SYSTEM = ("You are an experienced cardiologist and clinical epidemiologist. You give careful, calibrated "
               "probability estimates using only the information provided.")
SELECT_SYSTEM = "You are an expert in cardiovascular epidemiology and clinical risk prediction."
CRITIC_SYSTEM = ("You are a cardiovascular epidemiologist reviewing associations found in observational data. "
                 "You reason carefully about causality, confounding, reverse causation, and bias.")
EXPLAIN_SYSTEM = "You explain machine learning risk predictions to physicians clearly and accurately."
EXTRACT_SYSTEM = "You extract factual claims from text precisely and literally."


def few_shot_block(k, seed=SEED):
    """Build a balanced few-shot demonstration block of labeled CHD cases and controls sampled from the training split."""
    if k == 0:
        return ""
    pos = train_df[train_df[TARGET] == 1].sample(k // 2, random_state=seed)
    neg = train_df[train_df[TARGET] == 0].sample(k - k // 2, random_state=seed)
    shots = pd.concat([pos, neg]).sample(frac=1, random_state=seed)
    parts = ["Here are examples of other survey participants with known outcomes. The examples are balanced "
             "between outcomes and do not reflect the true base rate.\n"]
    for i, (_, r) in enumerate(shots.iterrows(), 1):
        outcome = "HAS coronary heart disease" if r[TARGET] == 1 else "does NOT have coronary heart disease"
        parts.append(f"Example {i}:\n{serialize_patient(r)}\nOutcome: {outcome}\n")
    return "\n".join(parts) + "\n"


def prediction_prompt(row, k, mode):
    """Assemble the system and user prompt for Experiment A (zero-shot or few-shot CHD risk prediction)."""
    head = (f"The following describes an adult who took part in a US national health examination survey. "
            f"About 4 in 100 adults in this survey report that a doctor has told them they have coronary heart "
            f"disease.\n\n{few_shot_block(k)}Participant to assess:\n{serialize_patient(row)}\n\n")
    if mode == "yes_no":
        return head + ("Has this person been told by a doctor that they have coronary heart disease? "
                       "Answer with a single word, Yes or No.")
    return head + ("Estimate the probability (0 to 100) that this person has been told by a doctor that they have "
                   "coronary heart disease. Reply only with JSON: {\"probability\": <number between 0 and 100>}")


def parse_probability(text):
    """Extract a numeric probability in [0, 1] from an LLM verbalized response, handling percentages and JSON formats."""
    js = parse_json(text, "probability")
    val = js.get("probability")
    if val is None:
        m = re.search(r"(\d+(?:\.\d+)?)", strip_thinking(text))
        val = float(m.group(1)) if m else None
    try:
        val = float(val)
        # The prompt asks for 0-100, but some models answer on a 0-1 scale (e.g. 0.24). A value strictly below 1
        # is read as a probability; 1 and above as a percentage (so "1" stays 1%).
        if 0 < val < 1:
            return val
        return float(np.clip(val, 0, 100)) / 100
    except (TypeError, ValueError):
        return np.nan


def select_prompt(var):
    """Build the Experiment B prompt asking an LLM to rate a predictor importance using only its name and unit."""
    label, unit = DATA_DICT[var]
    return (f"Task: identify which adults in a US national health examination survey have been told by a doctor "
            f"that they have coronary heart disease, using cross-sectional examination, laboratory and "
            f"questionnaire data.\n\nVariable: {label}{(' (' + unit + ')') if unit else ''}\n\n"
            f"Give an importance score between 0 and 1 for how useful this variable is for the task, based on "
            f"clinical and epidemiological knowledge. Reply only with JSON: "
            f"{{\"score\": <number between 0 and 1>, \"reason\": \"<one sentence>\"}}")


CATEGORIES = {
    "risk_factor": "plausibly causes or precedes coronary heart disease",
    "reverse_causation": "likely reflects consequences of diagnosed coronary heart disease or its treatment",
    "confounded_marker": "non-causal marker that shares causes with coronary heart disease",
    "detection_bias": "reflects who gets diagnosed rather than who has disease",
    "no_meaningful_association": "association is negligible",
}


def association_text(var):
    """Format an observed age-adjusted predictor-CHD association (odds ratio, CI, p-value) into prose for Experiment C."""
    rows = assoc[assoc["Variable"] == var]
    return "; ".join(f"{r.Contrast}: OR {r.OR:.2f} (95% CI {r.Lower:.2f}-{r.Upper:.2f})" for r in rows.itertuples())


def critic_prompt(var):
    """Assemble the Experiment C causal critique prompt asking an LLM to classify an association into one of five causal/bias categories."""
    cats = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    return (f"Data: a cross-sectional US national health examination survey of adults. The outcome is whether the "
            f"person reports ever being told by a doctor that they have coronary heart disease (prevalent, already "
            f"diagnosed disease). Predictors were measured at the survey visit, after any diagnosis.\n\n"
            f"Variable: {DATA_DICT[var][0]}\nObserved age-adjusted association with the outcome: {association_text(var)}\n\n"
            f"Classify the most likely explanation of this observed association into exactly one category:\n{cats}\n\n"
            f"Reply only with JSON: {{\"category\": \"<one category key>\", \"direction_matches_causal_expectation\": "
            f"<true or false>, \"explanation\": \"<two sentences at most>\"}}")


print("Example prediction prompt (zero-shot, yes/no mode):\n")
print(prediction_prompt(eval_df.iloc[0], 0, "yes_no"))

# %% [Cell 35]
# Experiment A reference: classical learning curves (logistic regression, gradient boosting) trained on 100 to
# 10,000 rows, so each LLM result can be read as 'worth about N labelled rows'.
def train_subsample(n, seed):
    """Stratified subsample of the training split with at least five cases."""
    if n >= len(train_df):
        return train_df
    sub, _ = train_test_split(train_df, train_size=n, stratify=train_df[TARGET], random_state=seed)
    if sub[TARGET].sum() < 5:
        extra = train_df[train_df[TARGET] == 1].drop(sub.index, errors="ignore").sample(5, random_state=seed)
        sub = pd.concat([sub.iloc[: n - 5], extra])
    return sub


learners = {"Logistic regression (L2)": lambda: build_pipeline("linear", LogisticRegression(C=0.5, max_iter=5000)),
            # min_child_weight=1: with only a handful of cases in small samples, the default of 5 blocks every split
            GBM_NAME: lambda: build_pipeline("tree", make_gbm(min_child_weight=1))}
sizes = [s for s in CONFIG["sample_sizes"] if s < len(train_df)] + [len(train_df)]
curve_rows = []
for n in sizes:
    for r in range(CONFIG["sample_repeats"] if n < len(train_df) else 1):
        sub = train_subsample(n, SEED + r)
        for lname, make in learners.items():
            m = make().fit(sub[ALL_FEATURES], sub[TARGET])
            curve_rows.append({"Method": lname, "n_train": n, "repeat": r,
                               "AUROC (eval set)": roc_auc_score(eval_df[TARGET], m.predict_proba(eval_df[ALL_FEATURES])[:, 1]),
                               "AUROC (full test)": roc_auc_score(test_df[TARGET], m.predict_proba(test_df[ALL_FEATURES])[:, 1])})
curves = pd.DataFrame(curve_rows)
curve_summary = curves.groupby(["Method", "n_train"])[["AUROC (eval set)", "AUROC (full test)"]].agg(["mean", "std"])
save_table(curve_summary, "12a_sample_efficiency_classical")
LR_CURVE = curves[curves.Method == "Logistic regression (L2)"].groupby("n_train")["AUROC (eval set)"].mean()


def equivalent_rows(auc):
    """Smallest training size at which mean logistic-regression AUROC on the evaluation set reaches `auc`."""
    reached = LR_CURVE[LR_CURVE >= auc]
    return int(reached.index.min()) if len(reached) else None

# %% [Cell 37]
# Experiment B reference: data-driven rankings of the 48 variables (LASSO, mutual information, GBM importance,
# univariate AUROC) and an analyst's clinical prior, and the top-k evaluation used for every ranking.
def var_of(colname):
    """Map a transformed column name back to its source variable."""
    for v in sorted(ALL_FEATURES, key=len, reverse=True):
        if colname == v or colname.startswith(v + "_"):
            return v
    return colname

Xtr, ytr = train_df[ALL_FEATURES], train_df[TARGET].values
rankings = {}

prep_t = make_preprocessor("tree", NUM_FEATURES, CAT_FEATURES).fit(Xtr)
Xt_tree = pd.DataFrame(prep_t.transform(Xtr), columns=prep_t.get_feature_names_out())
discrete = [c not in NUM_FEATURES for c in Xt_tree.columns]
mi = pd.Series(mutual_info_classif(Xt_tree.fillna(Xt_tree.median()), ytr, discrete_features=discrete, random_state=SEED),
               index=Xt_tree.columns)
rankings["Mutual information"] = mi.groupby(mi.index.map(var_of)).max()

prep_l = make_preprocessor("linear", NUM_FEATURES, CAT_FEATURES).fit(Xtr)
Xt_lin = pd.DataFrame(prep_l.transform(Xtr), columns=prep_l.get_feature_names_out())
lasso = LogisticRegressionCV(Cs=12, penalty="l1", solver="liblinear", cv=3, scoring="roc_auc",
                             max_iter=5000, random_state=SEED).fit(Xt_lin, ytr)
coef = pd.Series(np.abs(lasso.coef_[0]), index=Xt_lin.columns)
rankings["LASSO"] = coef.groupby(coef.index.map(var_of)).max()

gbm_rank = make_gbm().fit(Xt_tree, ytr)
if XGB_OK:
    imp = pd.Series(gbm_rank.get_booster().get_score(importance_type="total_gain")).reindex(Xt_tree.columns).fillna(0)
else:
    from sklearn.inspection import permutation_importance
    sub = np.random.default_rng(SEED).choice(len(ytr), min(8000, len(ytr)), replace=False)
    pi = permutation_importance(gbm_rank, Xt_tree.iloc[sub], ytr[sub], scoring="roc_auc", n_repeats=3,
                                random_state=SEED, n_jobs=-1)
    imp = pd.Series(np.clip(pi.importances_mean, 0, None), index=Xt_tree.columns)
rankings["Gradient boosting importance"] = imp.groupby(imp.index.map(var_of)).sum()

uni = {}
for c in ALL_FEATURES:
    x = Xtr[c]
    score = x if c in NUM_FEATURES else x.map(pd.Series(ytr, index=Xtr.index).groupby(x).mean())
    ok = score.notna().values
    uni[c] = abs(roc_auc_score(ytr[ok], score[ok]) - 0.5)
rankings["Univariate AUROC"] = pd.Series(uni)

CLINICAL_PRIOR = {  # analyst-specified, for illustration; to be reviewed by a clinician
    "Age": 1.0, "Diabetes": 0.85, "Glycohemoglobin": 0.75, "Systolic": 0.7, "HDL": 0.7, "Gender": 0.65,
    "Total-Cholesterol": 0.6, "Glucose": 0.6, "Triglycerides": 0.55, "Creatinine": 0.5, "Body-Mass-Index": 0.5,
    "Vigorous-work": 0.45, "Blood-Rel-Stroke": 0.45, "Diastolic": 0.4, "Moderate-work": 0.4,
    "Ratio-Family-Income-Poverty": 0.4, "Blood-Rel-Diabetes": 0.35, "Income-Band": 0.35, "White-Blood-Cells": 0.35,
    "Uric.Acid": 0.35, "X60-sec-pulse": 0.3, "Weight": 0.3, "Red-Cell-Distribution-Width": 0.3, "GGT": 0.25,
    "Albumin": 0.25, "Health-Insurance": 0.2, "Hemoglobin": 0.2, "LDH": 0.2, "ALT": 0.2, "AST": 0.2, "ALP": 0.2,
    "Segmented-Neutrophils": 0.2, "Lymphocyte": 0.2, "Height": 0.15, "Hematocrit": 0.15, "Monocyte": 0.15,
    "Platelet-count": 0.15, "Mean-Platelet-Vol": 0.15, "Bilirubin": 0.15, "Phosphorus": 0.15, "Eosinophils": 0.1,
    "Basophils": 0.1, "Red-Blood-Cells": 0.1, "Mean-Cell-Vol": 0.1, "MCH": 0.1, "MCHC": 0.1, "Protein": 0.1, "Iron": 0.1}
rankings["Clinical prior (analyst)"] = pd.Series({v: CLINICAL_PRIOR.get(v, 0.1) for v in ALL_FEATURES})

rank_df = pd.DataFrame(rankings).reindex(ALL_FEATURES).fillna(0)
save_table(rank_df.rank(ascending=False, method="first").astype(int).sort_values("Mutual information"),
           "13a_feature_rankings_baseline", round_=0)


def topk_auc(order, k, learner):
    """Train and evaluate an L2 logistic regression model using only the top-k variables from a given feature ranking."""
    feats = list(order[:k])
    num = [f for f in feats if f in NUM_FEATURES]; cat = [f for f in feats if f in CAT_FEATURES]
    if learner == "lr":
        pipe = build_pipeline("linear", LogisticRegression(max_iter=5000), num, cat)
    else:
        pipe = build_pipeline("tree", make_gbm(n_estimators=300), num, cat)
    pipe.fit(train_df[feats], train_df[TARGET])
    return roc_auc_score(test_df[TARGET], pipe.predict_proba(test_df[feats])[:, 1])

# %% [Cell 39]
# Experiment C reference: the analyst's label for each of the 21 observed associations (risk factor, reverse
# causation, confounded marker, detection bias or no meaningful association).
REFERENCE_LABELS_ALL = {  # provisional analyst reference standard
    "Total-Cholesterol": "reverse_causation", "Systolic": "reverse_causation", "X60-sec-pulse": "reverse_causation",
    "Vigorous-work": "reverse_causation", "Moderate-work": "reverse_causation",
    "Glycohemoglobin": "risk_factor", "Glucose": "risk_factor", "Diabetes": "risk_factor",
    "Triglycerides": "risk_factor", "Body-Mass-Index": "risk_factor", "HDL": "risk_factor",
    "Gender": "risk_factor", "Creatinine": "risk_factor",
    "GGT": "confounded_marker", "LDH": "confounded_marker", "Red-Cell-Distribution-Width": "confounded_marker",
    "White-Blood-Cells": "confounded_marker", "Ratio-Family-Income-Poverty": "confounded_marker",
    "Income-Band": "confounded_marker", "Health-Insurance": "detection_bias",
    "Hemoglobin": "no_meaningful_association",
}
REFERENCE_LABELS = {v: l for v, l in REFERENCE_LABELS_ALL.items() if v in ALL_FEATURES and (assoc["Variable"] == v).any()}
crit_vars = list(REFERENCE_LABELS)
save_table(pd.DataFrame([{"Variable": v, "Observed association": association_text(v), "Reference": REFERENCE_LABELS[v]}
                         for v in crit_vars]).set_index("Variable"), "14a_causal_reference_labels")
print("Example critic prompt:\n\n" + critic_prompt("Total-Cholesterol"))

# %% [Cell 41]
# Experiment D reference: a gradient boosting model with exact TreeSHAP values for 40 test participants, and the
# code that scores each claim in an explanation against those SHAP values.
prep_x = make_preprocessor("tree", NUM_FEATURES, CAT_FEATURES).fit(train_df[ALL_FEATURES])
Xs_tr = pd.DataFrame(prep_x.transform(train_df[ALL_FEATURES]), columns=prep_x.get_feature_names_out())
Xs_te = pd.DataFrame(prep_x.transform(test_df[ALL_FEATURES]), columns=prep_x.get_feature_names_out(), index=test_df.index)
gbm_exp = make_gbm().fit(Xs_tr, train_df[TARGET])
p_test = gbm_exp.predict_proba(Xs_te)[:, 1]
print(f"{GBM_NAME} test AUROC: {roc_auc_score(test_df[TARGET], p_test):.3f}")

explainer = shap.TreeExplainer(gbm_exp)
shap_sample = Xs_te.sample(min(2000, len(Xs_te)), random_state=SEED)
sv = explainer(shap_sample)
plt.figure(figsize=(10, 8))
shap.plots.beeswarm(sv, max_display=18, show=False)
plt.title(f"Figure 11. SHAP summary for {GBM_NAME} (test split sample)")
save_fig(plt.gcf(), "fig11_shap_beeswarm")

dep_vars = [v for v in ["Age", "Total-Cholesterol", "X60-sec-pulse"] if v in shap_sample.columns]
fig, axes = plt.subplots(1, len(dep_vars), figsize=(5.7 * len(dep_vars), 4.5))
for ax, v in zip(np.atleast_1d(axes), dep_vars):
    j = list(shap_sample.columns).index(v)
    ax.scatter(shap_sample[v], sv.values[:, j], s=6, alpha=0.4, c=shap_sample["Age"], cmap="viridis")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel=f"{DATA_DICT[v][0]} ({DATA_DICT[v][1]})", ylabel="SHAP value (log-odds)", title=DATA_DICT[v][0])
fig.suptitle("Figure 12. SHAP dependence (colour = age): low cholesterol and low pulse raise predicted risk", y=1.03)
fig.tight_layout()
save_fig(fig, "fig12_shap_dependence")


def shap_by_variable(row_values):
    """Aggregate one-hot-encoded TreeSHAP attributions back to the original clinical variable level."""
    s = pd.Series(row_values, index=Xs_te.columns)
    return s.groupby(s.index.map(var_of)).sum()

n_exp = CONFIG["llm"]["n_explain_patients"]
top_decile = test_df.index[p_test >= np.quantile(p_test, 0.9)]
exp_ids = np.concatenate([pd.Index(top_decile).to_series().sample(n_exp // 2, random_state=SEED).values,
                          test_df.index.drop(top_decile).to_series().sample(n_exp - n_exp // 2, random_state=SEED).values])
exp_shap = explainer(Xs_te.loc[exp_ids])
patient_attr = {pid: shap_by_variable(exp_shap.values[i]) for i, pid in enumerate(exp_ids)}
patient_risk = dict(zip(test_df.index, p_test))


def template_explanation(pid):
    """Generate a deterministic baseline explanation from the top-ranked SHAP attributions for comparison in Experiment D."""
    a = patient_attr[pid]; top = a.reindex(a.abs().sort_values(ascending=False).index)[:3]
    parts = [f"{DATA_DICT[v][0]} ({fmt_value(test_df.loc[pid, v])}) {'raised' if s > 0 else 'lowered'} the estimate"
             for v, s in top.items()]
    claims = [{"variable": v, "direction": "increases" if s > 0 else "decreases"} for v, s in top.items()]
    return f"The model estimated a {100*patient_risk[pid]:.0f}% probability. " + "; ".join(parts) + ".", claims


def shap_lines(pid, n=8):
    """Format the top positive and negative SHAP feature attributions into bullet points for grounded LLM explanations."""
    a = patient_attr[pid]; top = a.reindex(a.abs().sort_values(ascending=False).index)[:n]
    return "\n".join(f"- {DATA_DICT[v][0]} = {fmt_value(test_df.loc[pid, v])}: SHAP {s:+.3f} "
                     f"({'pushes risk up' if s > 0 else 'pushes risk down'})" for v, s in top.items())


def explain_prompt(pid, grounded):
    """Build the Experiment D prompt asking an LLM to explain a predicted CHD risk with (grounded) or without (ungrounded) SHAP values."""
    base = (f"A model estimated a {100*patient_risk[pid]:.0f}% probability that this survey participant has "
            f"diagnosed coronary heart disease.\n\nParticipant data:\n{serialize_patient(test_df.loc[pid])}\n\n")
    if grounded:
        return base + (f"The model's feature attributions (SHAP values on the log-odds scale; positive values raised the "
                       f"estimate) for the most influential variables were:\n{shap_lines(pid)}\n\n"
                       f"Write a 3 to 4 sentence explanation for a physician of why the model produced this estimate. "
                       f"Describe what the model relied on, not general clinical knowledge.")
    return base + "Write a 3 to 4 sentence explanation for a physician of why the model produced this estimate."


def extract_prompt(narrative):
    """Build the fixed-extractor prompt that parses structured (variable, direction) factual claims from a narrative explanation."""
    names = "\n".join(f"- {v}: {DATA_DICT[v][0]}" for v in ALL_FEATURES)
    return (f"Below is an explanation of a model's risk estimate. List every participant variable that the explanation "
            f"says raised or lowered the estimate (or increased or decreased risk). Use only these variable keys:\n"
            f"{names}\n\nExplanation:\n\"\"\"{narrative}\"\"\"\n\nReply only with JSON: {{\"claims\": "
            f"[{{\"variable\": \"<key>\", \"direction\": \"increases\" or \"decreases\"}}]}}")


def score_claims(pid, claims):
    """Score extracted explanation claims against ground-truth TreeSHAP attributions (precision, recall, direction accuracy, hallucination rate)."""
    a = patient_attr[pid]; order = a.abs().sort_values(ascending=False).index.tolist()
    top5, top3, top10 = set(order[:5]), set(order[:3]), set(order[:10])
    claims = [c for c in claims if isinstance(c, dict)]
    claimed = [c for c in claims if c.get("variable") in a.index and c.get("direction") in ("increases", "decreases")]
    invalid = len(claims) - len(claimed)
    vars_ = {c["variable"] for c in claimed}
    dir_ok = [((c["direction"] == "increases") == (a[c["variable"]] > 0)) for c in claimed]
    chol = [((c["direction"] == "increases") == (a[c["variable"]] > 0)) for c in claimed if c["variable"] == "Total-Cholesterol"]
    return {"Claims per explanation": len(claims),
            "Claim precision (top 5)": len(vars_ & top5) / len(vars_) if vars_ else np.nan,
            "Top-3 recall": len(vars_ & top3) / 3,
            "Direction accuracy": np.mean(dir_ok) if dir_ok else np.nan,
            "Direction accuracy, cholesterol": np.mean(chol) if chol else np.nan,
            "Unsupported claims": (sum(v not in top10 for v in vars_) + invalid) / max(len(claims), 1)}

print("Example grounded explanation prompt:\n")
print(explain_prompt(exp_ids[0], True)[:1500])

# %% [Cell 43]
# Run every enabled open-weight model through all four experiments, one model at a time, then free the GPU.
# Results are collected in LLM_PRED, LLM_SELECT, LLM_CRITIC and the explanation lists.
LLM_PRED = {}        # model -> {(mode, k): probabilities on eval_df}
LLM_SELECT = {}      # model -> pd.Series of importance scores
LLM_REASONS = {}     # model -> dict of reasons
LLM_CRITIC = {}      # model -> list of parsed JSON
LLM_NARR = {}        # model -> {"grounded": [...], "ungrounded": [...]}


def run_model(spec):
    """Execute Experiments A (prediction), B (variable selection), C (causal critique), and D (explanation generation) for one open-weight LLM."""
    llm = make_llm(spec)
    name = spec["name"]
    try:
        # Experiment A
        LLM_PRED[name] = {}
        for k in CONFIG["llm"]["few_shot_k"]:
            for mode in CONFIG["llm"]["score_modes"]:
                prompts = [prediction_prompt(r, k, mode) for _, r in eval_df.iterrows()]
                if mode == "yes_no":
                    p = llm.yes_probability(prompts, PRED_SYSTEM, desc=f"A yes/no k={k}")
                else:
                    p = np.array([parse_probability(t) for t in llm.generate(prompts, PRED_SYSTEM, 60, desc=f"A verbalized k={k}")])
                LLM_PRED[name][(mode, k)] = p
        # Experiment B
        resp = llm.generate([select_prompt(v) for v in ALL_FEATURES], SELECT_SYSTEM, 200, desc="B variable scores")
        scores, reasons = {}, {}
        for v, t in zip(ALL_FEATURES, resp):
            js = parse_json(t, "score")
            try:
                scores[v] = float(js.get("score"))
            except (TypeError, ValueError):
                scores[v] = np.nan
            reasons[v] = js.get("reason", "")
        LLM_SELECT[name], LLM_REASONS[name] = pd.Series(scores), reasons
        # Experiment C
        resp = llm.generate([critic_prompt(v) for v in crit_vars], CRITIC_SYSTEM, 300, desc="C causal critique")
        LLM_CRITIC[name] = [parse_json(t, "category") for t in resp]
        # Experiment D, narratives
        LLM_NARR[name] = {
            "grounded": llm.generate([explain_prompt(pid, True) for pid in exp_ids], EXPLAIN_SYSTEM, 350, desc="D grounded"),
            "ungrounded": llm.generate([explain_prompt(pid, False) for pid in exp_ids], EXPLAIN_SYSTEM, 350, desc="D ungrounded")}
    finally:
        llm.close()


LLM_CLAIMS = {}      # model -> condition -> list of claim lists
if LLM_AVAILABLE:
    for spec in MODEL_SPECS:
        try:
            run_model(spec)
        except Exception as e:
            print(f"{spec['name']} failed: {type(e).__name__}: {e}")
    # Claim extraction with one fixed extractor
    ext_spec = next((m for m in CONFIG["llm"]["models"] if m["name"] == CONFIG["llm"]["extractor"]), MODEL_SPECS[0])
    if LLM_NARR:
        ext = make_llm(ext_spec)
        try:
            for name, conds in LLM_NARR.items():
                LLM_CLAIMS[name] = {}
                for cond, narratives in conds.items():
                    resp = ext.generate([extract_prompt(t) for t in narratives], EXTRACT_SYSTEM, 400,
                                        desc=f"D claims from {name} ({cond})")
                    LLM_CLAIMS[name][cond] = [parse_claims(t) for t in resp]
        finally:
            ext.close()
    print("Models completed:", list(LLM_PRED))
else:
    print(f"LLM experiments skipped ({engine_msg}). Prompts are shown in each section.")

# %% [Cell 45]
# Experiment A results: AUROC, interval and Brier score for every model, scoring mode and shot count, and what
# drives each score (correlation with the label and with age and other key predictors).
def llm_score_drivers(preds, frame, features=("Age", "Glycohemoglobin", "Systolic", "Glucose")):
    """Spearman correlation of each LLM configuration's scores with the label and with key predictors.

    Shows what drives each score and whether the direction of that dependence changes with the number of shots.
    """
    from scipy.stats import spearmanr
    rows = []
    for name, by_cfg in preds.items():
        for (mode, k), p in by_cfg.items():
            ok = np.isfinite(p)
            row = {"Model": name, "Mode": mode, "Shots": k, "n": int(ok.sum()),
                   "rho (label)": spearmanr(frame[TARGET].values[ok], p[ok])[0] if ok.sum() >= 20 else np.nan}
            for f in features:
                x = frame[f].values[ok].astype(float)
                good = np.isfinite(x)
                row[f"rho ({f})"] = spearmanr(x[good], p[ok][good])[0] if good.sum() >= 20 else np.nan
            rows.append(row)
    return pd.DataFrame(rows).set_index(["Model", "Mode", "Shots"])


if LLM_PRED:
    rows = []
    yv = eval_df[TARGET].values
    for name, preds in LLM_PRED.items():
        for (mode, k), p in preds.items():
            ok = ~np.isnan(p)
            if ok.sum() < 20 or len(np.unique(yv[ok])) < 2:
                rows.append({"Model": name, "Mode": mode, "Shots": k, "Parsed": ok.mean()}); continue
            auc = roc_auc_score(yv[ok], p[ok]); lo, hi = bootstrap_ci(yv[ok], p[ok], roc_auc_score, n_boot=500)
            rows.append({"Model": name, "Mode": mode, "Shots": k, "Parsed": ok.mean(), "AUROC": auc,
                         "AUROC 95% CI": f"{lo:.3f}-{hi:.3f}", "Brier": brier_score_loss(yv[ok], p[ok]),
                         "Equivalent labelled rows (LR)": equivalent_rows(auc)})
    llm_tab = save_table(pd.DataFrame(rows).set_index(["Model", "Mode", "Shots"]), "12b_llm_prediction")
    RESULTS["llm_prediction"] = pd.DataFrame(rows)[["Model", "Mode", "Shots", "AUROC"]].dropna().round(3).to_dict("records")
    save_table(llm_score_drivers(LLM_PRED, eval_df), "12d_llm_score_drivers")
else:
    print("No LLM results: the learning curves below show the classical benchmarks only.")

fig, ax = plt.subplots(figsize=(11.5, 6))
for i, (mname, g) in enumerate(curves.groupby("Method")):
    s = g.groupby("n_train")["AUROC (eval set)"].agg(["mean", "std"]).fillna(0)
    ax.plot(s.index, s["mean"], "o-", label=mname, color=f"C{i}")
    ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], alpha=0.15, color=f"C{i}")
markers = {"verbalized": "s", "yes_no": "*"}
for j, (name, preds) in enumerate(LLM_PRED.items()):
    for (mode, k), p in preds.items():
        ok = ~np.isnan(p)
        if ok.sum() < 20:
            continue
        ax.scatter((k if k > 0 else 5) * (1 + 0.06 * j), roc_auc_score(eval_df[TARGET].values[ok], p[ok]), marker=markers[mode],
                   s=150 if mode == "yes_no" else 70, color=plt.cm.Reds(0.45 + 0.5 * j / max(1, len(LLM_PRED))),
                   edgecolor="k", zorder=5, label=f"{name} ({mode})" if k == CONFIG["llm"]["few_shot_k"][0] else None)
ax.set_xscale("log")
ax.set_xlabel("Labelled examples (log scale; LLMs plotted at k shots, zero-shot at 5)")
ax.set_ylabel("AUROC on the evaluation set")
ax.set_title("Figure 10. Sample efficiency: classical learners versus open-weight LLMs")
ax.legend(fontsize=8, loc="lower right")
save_fig(fig, "fig10_sample_efficiency")

# %% [Cell 46]
# Stacking test: does adding the best LLM score to full-data gradient boosting improve discrimination?
# Does the best LLM score add information beyond the full-data gradient boosting model?
if LLM_PRED:
    gbm_full = build_pipeline("tree", make_gbm()).fit(train_df[ALL_FEATURES], train_df[TARGET])
    p_gbm = gbm_full.predict_proba(eval_df[ALL_FEATURES])[:, 1]
    yv = eval_df[TARGET].values
    best = max(((n, key) for n, d in LLM_PRED.items() for key, p in d.items() if np.isfinite(p).sum() > 20),
               key=lambda nk: roc_auc_score(yv[np.isfinite(LLM_PRED[nk[0]][nk[1]])],
                                            LLM_PRED[nk[0]][nk[1]][np.isfinite(LLM_PRED[nk[0]][nk[1]])]))
    p_llm = LLM_PRED[best[0]][best[1]]
    p_llm = np.nan_to_num(p_llm, nan=np.nanmean(p_llm))
    logit = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
    Z = pd.DataFrame({"gbm": logit(p_gbm), "llm": logit(p_llm)})
    stack = np.zeros(len(yv))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Z, yv):
        stack[va] = LogisticRegression().fit(Z.iloc[tr], yv[tr]).predict_proba(Z.iloc[va])[:, 1]
    label = f"{best[0]} ({best[1][0]}, {best[1][1]}-shot)"
    save_table(pd.DataFrame({"AUROC": {f"{GBM_NAME} (full training split)": roc_auc_score(yv, p_gbm),
                                       label: roc_auc_score(yv, p_llm),
                                       f"Stack: {GBM_NAME} + {label}": roc_auc_score(yv, stack)}}), "12c_llm_stacking")
else:
    print("Skipped (requires LLM results).")

# %% [Cell 48]
# Experiment B results: top-k AUROC for every ranking, LLM rankings included, and where each method ranks the
# known biased (reverse-causation) variables.
all_rankings = dict(rankings)
for name, s in LLM_SELECT.items():
    all_rankings[f"LLM-Select: {name}"] = s.reindex(ALL_FEATURES).fillna(0)
rank_all = pd.DataFrame(all_rankings).reindex(ALL_FEATURES).fillna(0)
save_table(rank_all.rank(ascending=False, method="first").astype(int).sort_values("Mutual information"),
           "13b_feature_rankings_all", round_=0)
for name in LLM_REASONS:
    save_table(pd.DataFrame({"Score": LLM_SELECT[name], "Reason": pd.Series(LLM_REASONS[name])})
               .sort_values("Score", ascending=False), f"13c_llm_select_reasons_{re.sub('[^A-Za-z0-9]+', '_', name)}")

orders = {name: rank_all[name].sort_values(ascending=False).index.tolist() for name in rank_all.columns}
rng_ = np.random.default_rng(SEED)
for i in range(5):
    orders[f"Random {i}"] = [str(v) for v in rng_.permutation(ALL_FEATURES)]
topk_rows = []
for name, order in orders.items():
    for k in [k for k in CONFIG["topk_grid"] if k <= len(ALL_FEATURES)]:
        for learner in ["lr", "gbm"]:
            topk_rows.append({"Ranking": "Random (mean of 5)" if name.startswith("Random") else name, "k": k,
                              "Learner": "Logistic regression" if learner == "lr" else GBM_NAME,
                              "AUROC": topk_auc(order, k, learner)})
topk = pd.DataFrame(topk_rows).groupby(["Learner", "Ranking", "k"])["AUROC"].mean().reset_index()
full_auc = {"Logistic regression": topk_auc(ALL_FEATURES, len(ALL_FEATURES), "lr"),
            GBM_NAME: topk_auc(ALL_FEATURES, len(ALL_FEATURES), "gbm")}
save_table(topk.pivot_table(index=["Learner", "Ranking"], columns="k", values="AUROC"), "13d_topk_auroc")

fig, axes = plt.subplots(1, 3, figsize=(20, 6), gridspec_kw={"width_ratios": [1, 1, 0.95]})
for ax, learner in zip(axes[:2], ["Logistic regression", GBM_NAME]):
    for name, g in topk[topk["Learner"] == learner].groupby("Ranking"):
        style = dict(ls="--", color="gray") if name.startswith("Random") else {}
        lw = 2.6 if name.startswith("LLM-Select") or name.startswith("Clinical") else 1.4
        ax.plot(g["k"], g["AUROC"], "o-", ms=4, lw=lw, label=name, **style)
    ax.axhline(full_auc[learner], color="k", lw=0.8, ls=":", label="All variables")
    ax.set(xlabel="Number of variables selected (k)", ylabel="Test AUROC", title=learner)
    ax.legend(fontsize=7, loc="lower right")
sns.heatmap(rank_all.corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=axes[2],
            cbar=False, annot_kws={"size": 7})
axes[2].set_title("Spearman agreement between rankings"); axes[2].tick_params(labelsize=7)
fig.suptitle("Figure 13. Knowledge-driven versus data-driven variable selection", y=1.02)
fig.tight_layout(); save_fig(fig, "fig13_feature_selection")
bias_vars = [v for v in ["Health-Insurance", "Total-Cholesterol", "X60-sec-pulse", "GGT"] if v in rank_all.index]
save_table(rank_all.rank(ascending=False, method="first").astype(int).loc[bias_vars], "13e_rank_of_biased_variables", round_=0)

# %% [Cell 50]
# Experiment C results: agreement of each model with the reference labels (Cohen's kappa, raw agreement).
if LLM_CRITIC:
    crit = pd.DataFrame({"Variable": crit_vars, "Observed association": [association_text(v) for v in crit_vars],
                         "Reference": [REFERENCE_LABELS[v] for v in crit_vars]}).set_index("Variable")
    kappas = {}
    for name, parsed in LLM_CRITIC.items():
        lab = [p.get("category", "unparsed") if isinstance(p, dict) else "unparsed" for p in parsed]
        crit[name] = lab
        kappas[name] = cohen_kappa_score(crit["Reference"], crit[name])
    save_table(crit, "14b_causal_critic")
    kappa_df = save_table(pd.DataFrame({"Cohen's kappa": kappas,
                                        "Agreement": {n: (crit["Reference"] == crit[n]).mean() for n in kappas},
                                        "Cholesterol labelled reverse causation":
                                            {n: crit.loc["Total-Cholesterol", n] == "reverse_causation" if "Total-Cholesterol" in crit.index else np.nan
                                             for n in kappas}}), "14c_causal_critic_agreement")
    RESULTS["causal_critic_kappa"] = {k: round(float(v), 3) for k, v in kappas.items()}
    cats = list(CATEGORIES) + ["unparsed"]
    fig, axes = plt.subplots(1, len(kappas), figsize=(6.5 * len(kappas), 5), squeeze=False)
    for ax, name in zip(axes[0], kappas):
        cm = pd.crosstab(crit["Reference"], crit[name]).reindex(index=list(CATEGORIES), columns=cats, fill_value=0)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False)
        ax.set_title(f"{name} (kappa = {kappas[name]:.2f})"); ax.set_xlabel("LLM label"); ax.set_ylabel("Reference")
        ax.tick_params(labelsize=7)
    fig.suptitle("Figure 14. LLM versus reference causal labels", y=1.02)
    fig.tight_layout(); save_fig(fig, "fig14_causal_critic")
else:
    print("No LLM results for Experiment C.")

# %% [Cell 52]
# Experiment D results: precision, recall and direction accuracy of explanation claims, with and without the
# SHAP values given to the model, against a template explanation as reference.
faith_rows = []
for pid in exp_ids:
    _, claims = template_explanation(pid)
    faith_rows.append({"Generator": "Template (reference)", "Condition": "reference", "pid": pid, **score_claims(pid, claims)})
for name, conds in LLM_CLAIMS.items():
    for cond, claim_lists in conds.items():
        for pid, claims in zip(exp_ids, claim_lists):
            faith_rows.append({"Generator": name, "Condition": cond, "pid": pid, **score_claims(pid, claims)})
faith = pd.DataFrame(faith_rows)
metric_cols = ["Claims per explanation", "Claim precision (top 5)", "Top-3 recall", "Direction accuracy",
               "Direction accuracy, cholesterol", "Unsupported claims"]
faith_summary = save_table(faith.groupby(["Generator", "Condition"])[metric_cols].mean(), "15a_explanation_faithfulness")

pid0 = exp_ids[0]
display(Markdown(f"**Template**, participant {pid0} (predicted risk {100*patient_risk[pid0]:.0f}%):\n\n> {template_explanation(pid0)[0]}"))
for name, conds in LLM_NARR.items():
    for cond, texts in conds.items():
        display(Markdown(f"**{name}, {cond}**:\n\n> {texts[0]}"))

plot_df = faith_summary.reset_index()
plot_df["Label"] = plot_df["Generator"] + " / " + plot_df["Condition"]
fig, ax = plt.subplots(figsize=(13, 5))
plot_df.set_index("Label")[["Claim precision (top 5)", "Top-3 recall", "Direction accuracy", "Unsupported claims"]].T.plot.bar(
    ax=ax, width=0.8, colormap="tab20")
ax.set_ylim(0, 1.05); ax.set_ylabel("Mean over participants"); ax.tick_params(axis="x", rotation=0)
ax.set_title("Figure 15. Faithfulness of explanations to the model's SHAP attributions"); ax.legend(fontsize=7, ncol=2)
save_fig(fig, "fig15_explanation_faithfulness")
RESULTS["faithfulness"] = faith_summary.round(3).reset_index().to_dict("records")

# %% [Cell 54]
# Unified comparison: every classical model, ensemble and LLM configuration scored on the same 400 participants,
# with recalibrated Brier score and a paired bootstrap test of the AUROC difference against logistic regression.
yv = eval_df[TARGET].values
natural_prevalence = CONFIG["llm"]["eval_mode"] == "full_test"
logit = lambda q: np.log(np.clip(q, 1e-4, 1 - 1e-4) / (1 - np.clip(q, 1e-4, 1 - 1e-4)))
UNI = {}      # display name -> (family, probabilities on eval_df)
FITTED = {}   # display name -> fitted classical pipeline (saved in Section 15)

# Classical models trained on the full training split
classical = {"Age only (logistic)": ("linear", LogisticRegression(max_iter=5000), ["Age"], [])}
for name, (kind, est) in model_zoo().items():
    classical[name] = (kind, est, NUM_FEATURES, CAT_FEATURES)
for name, (kind, est, num, cat) in classical.items():
    cols = num + cat
    pipe = build_pipeline(kind, clone(est), num, cat).fit(train_df[cols], train_df[TARGET])
    FITTED[name] = pipe
    UNI[name] = ("Classical ML", pipe.predict_proba(eval_df[cols])[:, 1])

# Every LLM configuration (missing outputs are filled with the median score; parse rates are reported)
PARSE = {}
for name, preds in LLM_PRED.items():
    for (mode, k), p in preds.items():
        ok = np.isfinite(p)
        if ok.sum() < 20 or len(np.unique(yv[ok])) < 2:
            continue
        label = f"{name} | {mode} | {k}-shot"
        UNI[label] = ("Open-weight LLM", np.where(ok, p, np.nanmedian(p)))
        PARSE[label] = ok.mean()


def recalibrated_brier(y, p, seed=SEED):
    """Brier score after 5-fold cross-validated logistic recalibration of the log-odds."""
    z = logit(p).reshape(-1, 1)
    q = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(z, y):
        q[va] = LogisticRegression().fit(z[tr], y[tr]).predict_proba(z[va])[:, 1]
    return brier_score_loss(y, q), q


def paired_auc_difference(y, p, p_ref, n_boot=CONFIG["n_boot"], seed=SEED):
    """Compute the paired bootstrap difference in AUROC and two-sided p-value between two predictors evaluated on the same test set."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
        d.append(roc_auc_score(y[b], p[b]) - roc_auc_score(y[b], p_ref[b]))
    d = np.array(d)
    return roc_auc_score(y, p) - roc_auc_score(y, p_ref), np.percentile(d, 2.5), np.percentile(d, 97.5), \
        min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


# Combined ensemble: logistic regression + gradient boosting + best configuration of each LLM
best_llm = {}
for label, (fam, p) in UNI.items():
    if fam == "Open-weight LLM":
        base = label.split(" | ")[0]
        if base not in best_llm or roc_auc_score(yv, p) > roc_auc_score(yv, UNI[best_llm[base]][1]):
            best_llm[base] = label
stack_inputs = ["Logistic regression (L2)", GBM_NAME] + list(best_llm.values())
Z = np.column_stack([logit(UNI[m][1]) for m in stack_inputs])
p_stack = np.zeros(len(yv))
for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Z, yv):
    p_stack[va] = LogisticRegression(C=1.0, max_iter=2000).fit(Z[tr], yv[tr]).predict_proba(Z[va])[:, 1]
if best_llm:
    UNI["Stacked ensemble (classical + LLMs)"] = ("Ensemble", p_stack)
    Zc = np.column_stack([logit(UNI[m][1]) for m in stack_inputs[:2]])
    p_stack_c = np.zeros(len(yv))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Zc, yv):
        p_stack_c[va] = LogisticRegression(max_iter=2000).fit(Zc[tr], yv[tr]).predict_proba(Zc[va])[:, 1]
    UNI["Stacked ensemble (classical only)"] = ("Ensemble", p_stack_c)

ref = UNI["Logistic regression (L2)"][1]
rows = []
for label, (fam, p) in UNI.items():
    lo, hi = bootstrap_ci(yv, p, roc_auc_score)
    rb, _ = recalibrated_brier(yv, p)
    d, dlo, dhi, pval = paired_auc_difference(yv, p, ref) if label != "Logistic regression (L2)" else (0.0, 0.0, 0.0, 1.0)
    rows.append({"Model": label, "Family": fam, "AUROC": roc_auc_score(yv, p), "AUROC 95% CI": f"{lo:.3f}-{hi:.3f}",
                 "AUPRC": average_precision_score(yv, p), "Brier (raw)": brier_score_loss(yv, p),
                 "Brier (recalibrated)": rb, "Delta AUROC vs logistic": d, "Delta 95% CI": f"{dlo:+.3f} to {dhi:+.3f}",
                 "p (vs logistic)": pval, "Parse rate": PARSE.get(label, np.nan),
                 "Equivalent labelled rows (LR curve)": equivalent_rows(roc_auc_score(yv, p)) if fam == "Open-weight LLM" else np.nan})
unified = pd.DataFrame(rows).sort_values("AUROC", ascending=False).set_index("Model")
save_table(unified, "16a_unified_leaderboard")
print(f"Evaluation set: {len(yv)} participants, {int(yv.sum())} cases "
      f"({'natural prevalence' if natural_prevalence else 'case-enriched; AUPRC and Brier are specific to this set'}).")
RESULTS["unified"] = unified[["Family", "AUROC", "AUPRC", "Brier (recalibrated)", "Delta AUROC vs logistic", "p (vs logistic)"]] \
    .astype({"AUROC": float}).round(3).reset_index().to_dict("records")

# %% [Cell 55]
# Figures for the unified comparison (AUROC with intervals for every model, ROC of the best model per family).
FAMILY_COLORS = {"Classical ML": "#2E86C1", "Open-weight LLM": "#C0392B", "Ensemble": "#27AE60"}
u = unified.reset_index()
fig, axes = plt.subplots(1, 2, figsize=(17, max(5, 0.36 * len(u) + 1.5)), gridspec_kw={"width_ratios": [1.25, 1]})
ypos = np.arange(len(u))[::-1]
ci = u["AUROC 95% CI"].str.split("-", expand=True).astype(float)
axes[0].errorbar(u["AUROC"], ypos, xerr=[u["AUROC"] - ci[0], ci[1] - u["AUROC"]], fmt="none", ecolor="gray", lw=1)
axes[0].scatter(u["AUROC"], ypos, c=[FAMILY_COLORS[f] for f in u["Family"]], s=45, zorder=3)
axes[0].axvline(unified.loc["Logistic regression (L2)", "AUROC"], color="k", ls=":", lw=1)
axes[0].set_yticks(ypos); axes[0].set_yticklabels(u["Model"], fontsize=8)
axes[0].set_xlabel("AUROC on the shared evaluation set (95% CI)")
axes[0].set_title("A. All models on the same participants (dotted: logistic regression)")
for fam, col in FAMILY_COLORS.items():
    if fam in set(u["Family"]):
        axes[0].scatter([], [], c=col, label=fam)
axes[0].legend(fontsize=8, loc="lower right")

best_per_family = u.sort_values("AUROC", ascending=False).groupby("Family").head(1)
for _, r in best_per_family.iterrows():
    fpr, tpr, _ = roc_curve(yv, UNI[r["Model"]][1])
    axes[1].plot(fpr, tpr, color=FAMILY_COLORS[r["Family"]], lw=2, label=f"{r['Model']} ({r['AUROC']:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="B. ROC curve of the best model in each family")
axes[1].legend(fontsize=8, loc="lower right")
fig.suptitle("Figure 16. Unified comparison of classical and open-weight language models", y=1.01)
fig.tight_layout()
save_fig(fig, "fig16_unified_comparison")

if natural_prevalence:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for _, r in best_per_family.iterrows():
        p = UNI[r["Model"]][1]
        frac, mp = calibration_curve(yv, p, n_bins=10, strategy="quantile")
        axes[0].plot(mp, frac, "o-", ms=4, color=FAMILY_COLORS[r["Family"]], label=r["Model"])
        thr = np.linspace(0.01, 0.40, 60)
        axes[1].plot(thr, net_benefit(yv, p, thr), color=FAMILY_COLORS[r["Family"]], label=r["Model"])
    axes[0].plot([0, 0.6], [0, 0.6], "k--", lw=0.8)
    axes[0].set(xlim=(0, 0.6), ylim=(0, 0.6), xlabel="Mean predicted risk", ylabel="Observed proportion", title="A. Calibration (raw probabilities)")
    treat_all = yv.mean() - (1 - yv.mean()) * thr / (1 - thr)
    axes[1].plot(thr, treat_all, color="gray", ls=":", label="Treat all"); axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set(ylim=(-0.01, yv.mean() + 0.005), xlabel="Risk threshold", ylabel="Net benefit", title="B. Decision curves")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle("Figure 17. Calibration and clinical utility of the best model in each family (natural prevalence)", y=1.01)
    fig.tight_layout(); save_fig(fig, "fig17_unified_calibration_dca")
else:
    print("Calibration and decision curves are shown only when CONFIG['llm']['eval_mode'] = 'full_test'.")

# %% [Cell 58]
# Save every trained classical model with a model card (data hash, features, training size, versions).
import joblib, sklearn, platform, datetime
MODEL_DIR = OUT / "models"; MODEL_DIR.mkdir(parents=True, exist_ok=True)
slug = lambda s: "__".join(re.sub(r"[^A-Za-z0-9]+", "_", part).strip("_") for part in s.split("__"))   # keeps "__all_data"
data_sha = hashlib.sha256(Path(CONFIG["data_path"]).read_bytes()).hexdigest()[:16]
versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "xgboost": getattr(xgb, "__version__", None) if XGB_OK else None}


def model_card(name, family, features, n_train, extra=None):
    """Assemble a structured JSON model card recording training metadata, features, hyperparameters, and validation metrics."""
    row = unified.loc[name] if name in unified.index else None
    card = {"name": name, "family": family, "saved": datetime.datetime.now().isoformat(timespec="seconds"),
            "data_file_sha256_16": data_sha, "target": TARGET, "features": features,
            "categorical_levels": {c: sorted(map(str, df[c].dropna().unique())) for c in features if c in CAT_FEATURES},
            "n_train": int(n_train), "train_prevalence": float(train_df[TARGET].mean()),
            "evaluation_set": {"mode": CONFIG["llm"]["eval_mode"], "n": int(len(eval_df)), "cases": int(eval_df[TARGET].sum())},
            "performance_eval_set": None if row is None else {k: (float(row[k]) if isinstance(row[k], (int, float, np.floating)) else row[k])
                                                               for k in ["AUROC", "AUROC 95% CI", "AUPRC", "Brier (recalibrated)"]},
            "performance_cross_validation": RESULTS.get("leaderboard", {}).get(name),
            "versions": versions, "seed": SEED}
    card.update(extra or {})
    return card


saved = []
for name, pipe in FITTED.items():
    feats = ["Age"] if name.startswith("Age only") else ALL_FEATURES
    path = MODEL_DIR / f"{slug(name)}.joblib"
    joblib.dump(pipe, path)
    extra = {}
    if name == "XGBoost" and XGB_OK:
        native = MODEL_DIR / "XGBoost_native.json"
        pipe.named_steps["model"].save_model(native)
        extra["native_model"] = native.name
        extra["note"] = "The native model expects the preprocessed matrix; use the joblib pipeline for raw cleaned data."
    (MODEL_DIR / f"{slug(name)}.json").write_text(json.dumps(model_card(name, "Classical ML", feats, len(train_df), extra), indent=2, default=str))
    saved.append({"Model": name, "File": path.name, "Size (KB)": round(path.stat().st_size / 1024, 1)})

# Stacked ensembles
for sname in [s for s in UNI if s.startswith("Stacked ensemble")]:
    inputs = stack_inputs if "LLMs" in sname else stack_inputs[:2]
    Zs = np.column_stack([logit(UNI[m][1]) for m in inputs])
    stacker = LogisticRegression(max_iter=2000).fit(Zs, yv)   # final stacker fitted on the whole evaluation set
    path = MODEL_DIR / f"{slug(sname)}.joblib"
    joblib.dump({"stacker": stacker, "inputs": inputs, "input_scale": "log-odds"}, path)
    (MODEL_DIR / f"{slug(sname)}.json").write_text(json.dumps(model_card(sname, "Ensemble", inputs, len(yv),
        {"note": "Fitted on the evaluation set; LLM inputs require the same prompts, shots and scoring mode."}), indent=2, default=str))
    saved.append({"Model": sname, "File": path.name, "Size (KB)": round(path.stat().st_size / 1024, 1)})

# Optional refit on all participants for deployment
if CONFIG["save"]["refit_on_all_data"]:
    for name, (kind, est, num, cat) in classical.items():
        pipe = build_pipeline(kind, clone(est), num, cat).fit(df[num + cat], y_all)
        path = MODEL_DIR / f"{slug(name)}__all_data.joblib"
        joblib.dump(pipe, path)
        (MODEL_DIR / f"{slug(name)}__all_data.json").write_text(json.dumps(model_card(name, "Classical ML", num + cat, len(df),
            {"refit_on_all_data": True}), indent=2, default=str))
        saved.append({"Model": name + " (all data)", "File": path.name, "Size (KB)": round(path.stat().st_size / 1024, 1)})

# LLM manifest (no weights are trained here)
manifest = {"engine": ENGINE, "models": []}
for spec in MODEL_SPECS:
    entry = {k: spec.get(k) for k in ["name", "hf_id", "ollama_tag", "params_b", "quant", "chat_kwargs"]}
    entry["precision_used"] = LLM_PRECISION.get(spec["name"])
    entry["ran_in_this_session"] = spec["name"] in LLM_PRED
    try:
        from huggingface_hub import model_info
        entry["revision_sha"] = model_info(spec["hf_id"]).sha
    except Exception:
        entry["revision_sha"] = None
    manifest["models"].append(entry)
manifest.update({"score_modes": CONFIG["llm"]["score_modes"], "few_shot_k": CONFIG["llm"]["few_shot_k"],
                 "eval_mode": CONFIG["llm"]["eval_mode"], "response_cache": Path(CONFIG["llm"]["cache_path"]).name,
                 "prompts": {"prediction_system": PRED_SYSTEM, "selection_system": SELECT_SYSTEM, "critic_system": CRITIC_SYSTEM,
                             "explain_system": EXPLAIN_SYSTEM, "extract_system": EXTRACT_SYSTEM}})
(MODEL_DIR / "llm_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
save_table(pd.DataFrame(saved).set_index("Model"), "17a_saved_models")
print(f"Saved to {MODEL_DIR.resolve()}")

# %% [Cell 60]
# Reload the saved models and score new participants, to check that the saved files reproduce the results.
def load_model(name, models_dir=MODEL_DIR):
    """Load a saved classical pipeline and its model card."""
    pipe = joblib.load(Path(models_dir) / f"{slug(name)}.joblib")
    card = json.loads((Path(models_dir) / f"{slug(name)}.json").read_text())
    return pipe, card


def score_new_data(name, new_raw, models_dir=MODEL_DIR):
    """Score new participants given in the raw file layout: cleans them exactly as in Section 2, then predicts."""
    pipe, card = load_model(name, models_dir)
    new_clean, _, _ = clean_data(new_raw)
    missing = [c for c in card["features"] if c not in new_clean]
    if missing:
        raise ValueError(f"New data lack predictors: {missing}")
    return pipe.predict_proba(new_clean[card["features"]])[:, 1]


# Check: every reloaded model reproduces its original predictions on the evaluation set
checks = []
for name in FITTED:
    pipe, card = load_model(name)
    p = pipe.predict_proba(eval_df[card["features"]])[:, 1]
    checks.append({"Model": name, "Max absolute difference": float(np.max(np.abs(p - UNI[name][1])))})
check_df = save_table(pd.DataFrame(checks).set_index("Model"), "17b_reload_check", round_=12)
assert (check_df["Max absolute difference"] < 1e-9).all(), "A reloaded model did not reproduce its predictions"
print("All saved models reload and reproduce their predictions exactly.")
print("\nExample: score_new_data('Logistic regression (L2)', raw.head(5)) ->",
      np.round(score_new_data("Logistic regression (L2)", raw.head(5)), 4))

# %% [Cell 62]
# Export the linear models as plain constants (JSON and a C header) for hardware use, and check that the
# portable version gives the same predictions.
LINEAR_EXPORT = ["Logistic regression (L2)", "LASSO logistic regression", "Age only (logistic)"]


def export_linear_model(name, models_dir=MODEL_DIR):
    """Write every constant of a saved linear pipeline to JSON and a C header. Returns the constants."""
    pipe, card = load_model(name, models_dir)
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    coef, k = model.coef_.ravel(), 0
    numeric, categorical = [], []
    for block, trans, cols in prep.transformers_:
        if block == "remainder" or trans == "drop":
            continue
        if block in ("skew", "num"):
            imp, sc = trans.named_steps["imp"], trans.named_steps["sc"]
            for j, col in enumerate(cols):
                numeric.append({"feature": col, "impute": float(imp.statistics_[j]), "log1p": block == "skew",
                                "mean": float(sc.mean_[j]), "scale": float(sc.scale_[j]), "coef": float(coef[k])})
                k += 1
        elif block == "cat":
            imp, ohe = trans.named_steps["imp"], trans.named_steps["ohe"]
            for j, col in enumerate(cols):
                levels = [str(v) for v in ohe.categories_[j]]
                categorical.append({"feature": col, "impute": str(imp.statistics_[j]), "levels": levels,
                                    "coefs": [float(c) for c in coef[k:k + len(levels)]]})
                k += len(levels)
        else:
            raise ValueError(f"Unexpected preprocessing block '{block}' in {name}")
    assert k == len(coef), f"{name}: {k} exported coefficients, model has {len(coef)}"
    params = {"model": name, "intercept": float(model.intercept_[0]), "numeric": numeric, "categorical": categorical,
              "formula": "p = sigmoid(intercept + sum(coef * (g(x) - mean) / scale) + sum(coef[level]))",
              "missing_values": "numeric: training median; categorical: training mode; unseen level: contributes 0",
              "source_pipeline": f"{slug(name)}.joblib", "versions": versions}
    base = MODEL_DIR / f"{slug(name)}__portable"
    base.with_suffix(".json").write_text(json.dumps(params, indent=2))
    base.with_suffix(".h").write_text(c_header(params))
    return params


def cfloat(x):
    """A valid C single-precision literal, e.g. 48 -> 48.0f, 1e-05 -> 1e-05f."""
    s = f"{x:.9g}"
    return (s if any(ch in s for ch in ".e") else s + ".0") + "f"


def c_header(params):
    """C header with the numeric constants as float arrays (categorical levels listed in comments)."""
    tag = slug(params["model"]).replace("__", "_").upper()
    arr = lambda key: ", ".join(cfloat(v[key]) for v in params["numeric"])
    lines = [f"/* Portable constants for: {params['model']}. Generated by the CHD notebook. */",
             f"#ifndef {tag}_H", f"#define {tag}_H", "",
             f"#define {tag}_N_NUMERIC {len(params['numeric'])}",
             f"static const float {tag}_INTERCEPT = {cfloat(params['intercept'])};"]
    if params["numeric"]:
        lines += [f"/* Order: {', '.join(v['feature'] for v in params['numeric'])} */",
                  f"static const float {tag}_IMPUTE[] = {{{arr('impute')}}};",
                  f"static const unsigned char {tag}_LOG1P[] = {{{', '.join(str(int(v['log1p'])) for v in params['numeric'])}}};",
                  f"static const float {tag}_MEAN[] = {{{arr('mean')}}};",
                  f"static const float {tag}_SCALE[] = {{{arr('scale')}}};",
                  f"static const float {tag}_COEF[] = {{{arr('coef')}}};"]
    for v in params["categorical"]:
        ctag = slug(v["feature"]).upper()
        lines += [f"/* {v['feature']}: levels {v['levels']}, missing -> '{v['impute']}' */",
                  f"static const float {tag}_{ctag}_COEF[] = {{{', '.join(cfloat(c) for c in v['coefs'])}}};"]
    return "\n".join(lines + ["", "#endif", ""])


def predict_portable(params, X, dtype=np.float64):
    """Score participants from the exported constants with NumPy only (no scikit-learn)."""
    z = np.full(len(X), params["intercept"], dtype=dtype)
    for v in params["numeric"]:
        x = pd.to_numeric(X[v["feature"]], errors="coerce").to_numpy(dtype=dtype)
        x = np.where(np.isnan(x), dtype(v["impute"]), x)
        if v["log1p"]:
            x = np.log1p(x)
        z += dtype(v["coef"]) * (x - dtype(v["mean"])) / dtype(v["scale"])
    for v in params["categorical"]:
        c = X[v["feature"]].astype(object).where(X[v["feature"]].notna(), v["impute"]).astype(str).to_numpy()
        for level, w in zip(v["levels"], v["coefs"]):
            z += dtype(w) * (c == level)
    return 1.0 / (1.0 + np.exp(-z))


export_names = LINEAR_EXPORT + [f"{n}__all_data" for n in LINEAR_EXPORT
                                if (MODEL_DIR / f"{slug(n)}__all_data.joblib").exists()]
portable_rows = []
for name in export_names:
    params = export_linear_model(name)
    params = json.loads((MODEL_DIR / f"{slug(name)}__portable.json").read_text())   # verify from the file itself
    pipe, card = load_model(name)
    X = eval_df[card["features"]]
    p_ref = pipe.predict_proba(X)[:, 1]
    p64, p32 = predict_portable(params, X, np.float64), predict_portable(params, X, np.float32)
    portable_rows.append({"Model": name, "Constants": len(params["numeric"]) * 5 + sum(len(v["levels"]) for v in params["categorical"]) + 1,
                          "Max |difference|, float64": float(np.max(np.abs(p64 - p_ref))),
                          "Max |difference|, float32": float(np.max(np.abs(p32 - p_ref))),
                          "AUROC, pipeline": roc_auc_score(eval_df[TARGET], p_ref),
                          "AUROC, float32 export": roc_auc_score(eval_df[TARGET], p32)})
portable_df = save_table(pd.DataFrame(portable_rows).set_index("Model"), "17c_portable_export_check", round_=10)
assert (portable_df["Max |difference|, float64"] < 1e-9).all(), "A portable export does not reproduce its pipeline"
print("Every exported linear model reproduces its pipeline from the constants alone.")
print(f"Files: {', '.join(sorted(p.name for p in MODEL_DIR.glob('*__portable.*')))}")

# %% [Cell 63]
# Write the numbers behind each manuscript figure to figure_data/, so the Word builder can draw native charts.
# Figure source data: the numbers behind each manuscript figure, so the manuscripts can draw them as native,
# editable Word charts. Curves are resampled on fixed grids to keep the charts light.
FIGDATA = OUT / "figure_data"
FIGDATA.mkdir(parents=True, exist_ok=True)
GRID = np.linspace(0, 1, 101)


def _roc_grid(y, p):
    """True positive rate at each false positive rate in GRID (a light, fixed-size ROC curve for the charts)."""
    fpr, tpr, _ = roc_curve(y, p)
    return np.interp(GRID, fpr, tpr)


def _pr_grid(y, p):
    """Precision at each recall in GRID (a light, fixed-size precision-recall curve for the charts)."""
    prec, rec, _ = precision_recall_curve(y, p)
    order = np.argsort(rec)        # recall is decreasing in sklearn's output
    return np.interp(GRID, rec[order], prec[order])


# fig02 B: correlations with CHD before and after NearMiss-2 (12 most distorted)
corr_cmp.head(12).rename_axis("Variable").to_csv(FIGDATA / "fig02b_nearmiss_correlations.csv")
# fig04: ROC and PR curves of every classical model (out-of-fold)
pd.DataFrame({"FPR": GRID, **{m: _roc_grid(y_all, p) for m, p in OOF.items()}}).to_csv(FIGDATA / "fig04a_roc.csv", index=False)
pd.DataFrame({"Recall": GRID, **{m: _pr_grid(y_all, p) for m, p in OOF.items()}}).to_csv(FIGDATA / "fig04b_pr.csv", index=False)
pd.DataFrame({"Model": list(OOF), "AUROC": [roc_auc_score(y_all, p) for p in OOF.values()],
              "AUPRC": [average_precision_score(y_all, p) for p in OOF.values()],
              "Prevalence": y_all.mean()}).to_csv(FIGDATA / "fig04_summary.csv", index=False)
# fig06: reliability diagram (deciles) and decision curves
_cal = []
for m, p in calib_models.items():
    frac, mean_pred = calibration_curve(y_all, p, n_bins=10, strategy="quantile")
    _cal += [{"Model": m, "Mean predicted": a, "Observed": b} for a, b in zip(mean_pred, frac)]
pd.DataFrame(_cal).to_csv(FIGDATA / "fig06a_calibration.csv", index=False)
_thr = np.linspace(0.01, 0.40, 60)
pd.DataFrame({"Threshold": _thr, **{m: net_benefit(y_all, p, _thr) for m, p in calib_models.items()},
              "Treat all": y_all.mean() - (1 - y_all.mean()) * _thr / (1 - _thr),
              "Treat none": 0.0}).to_csv(FIGDATA / "fig06b_dca.csv", index=False)
# fig08 B: median (IQR) of cholesterol and pulse by age band and CHD status
_lip = df.assign(AgeBand=pd.cut(df["Age"], [19, 39, 49, 59, 69, 79, 90],
                                labels=["20-39", "40-49", "50-59", "60-69", "70-79", "80+"]),
                 Status=np.where(df[TARGET] == 1, "CHD", "No CHD"))
_rows = []
for v in ["Total-Cholesterol", "X60-sec-pulse"]:
    for (band, st), s in _lip.groupby(["AgeBand", "Status"], observed=True)[v]:
        _rows.append({"Variable": v, "Label": DATA_DICT[v][0], "Unit": DATA_DICT[v][1], "Age band": band,
                      "Status": st, "Median": s.median(), "Q1": s.quantile(0.25), "Q3": s.quantile(0.75), "n": s.count()})
pd.DataFrame(_rows).to_csv(FIGDATA / "fig08b_by_age_band.csv", index=False)
# fig09: prevalence by cycle (train/test) and calibration on the later cycles
if "TEMP_PRED" in globals():
    by_cycle.assign(Split=["Training" if c in train_cycles else "Test" for c in by_cycle.index]) \
        .rename_axis("Survey cycle").to_csv(FIGDATA / "fig09a_cycles.csv")
    _cal = []
    for m, p in TEMP_PRED.items():
        frac, mean_pred = calibration_curve(y_all[te_m], p, n_bins=10, strategy="quantile")
        _cal += [{"Model": m, "Mean predicted": a, "Observed": b} for a, b in zip(mean_pred, frac)]
    pd.DataFrame(_cal).to_csv(FIGDATA / "fig09b_calibration.csv", index=False)
# fig10: learning curves (mean, sd by training size)
curves.groupby(["Method", "n_train"])["AUROC (eval set)"].agg(["mean", "std"]).reset_index() \
    .to_csv(FIGDATA / "fig10_learning_curves.csv", index=False)
# fig11: SHAP: mean |SHAP| and direction (correlation of value with SHAP) for each transformed column
_sv = pd.DataFrame(sv.values, columns=shap_sample.columns)
_dir = {c: (np.corrcoef(shap_sample[c].astype(float), _sv[c])[0, 1]
            if shap_sample[c].astype(float).std() > 0 and _sv[c].std() > 0 else np.nan) for c in _sv.columns}
pd.DataFrame({"Feature": _sv.columns, "Mean |SHAP|": _sv.abs().mean().values,
              "Direction (corr of value with SHAP)": [_dir[c] for c in _sv.columns]}) \
    .sort_values("Mean |SHAP|", ascending=False).to_csv(FIGDATA / "fig11_shap_importance.csv", index=False)
# fig13 C: Spearman agreement between rankings
rank_all.corr(method="spearman").to_csv(FIGDATA / "fig13c_rank_agreement.csv")
# fig16 B: ROC of the best model in each family on the shared evaluation set
_best = unified.reset_index().sort_values("AUROC", ascending=False).groupby("Family").head(1)
pd.DataFrame({"FPR": GRID, **{f"{r['Model']} ({r['AUROC']:.3f})": _roc_grid(yv, UNI[r["Model"]][1])
                              for _, r in _best.iterrows()}}).to_csv(FIGDATA / "fig16b_roc_best_per_family.csv", index=False)
print(f"Figure source data: {len(list(FIGDATA.glob('*.csv')))} files in {FIGDATA}")

# %% [Cell 64]
# Write results_summary.json, the short machine-readable summary that the manuscripts and report read.
RESULTS.update({"n": int(len(df)), "cases": int(y_all.sum()), "prevalence": float(y_all.mean()),
                "predictors": ALL_FEATURES, "llm_engine": ENGINE,
                "llm_models": list(LLM_PRED)})
with open(OUT / "results_summary.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)

best = leaderboard.index[0]
lines = [
    f"- Cohort: {RESULTS['n']:,} adults, {RESULTS['cases']:,} with prevalent CHD ({RESULTS['prevalence']:.1%}); {len(ALL_FEATURES)} predictors (identifiers excluded).",
    f"- Original protocol accuracy {RESULTS['original_accuracy']:.3f}; predicting no CHD for everyone scores {proto_df.iloc[3]['Accuracy']:.3f} at natural prevalence.",
    f"- Most distorted variable under NearMiss-2: {RESULTS['nearmiss_most_distorted']['variable']}.",
    f"- Best leakage-free model: {best} (AUROC {leaderboard.loc[best, 'AUROC']:.3f}, AUPRC {leaderboard.loc[best, 'AUPRC']:.3f}); "
    f"age alone {leaderboard.loc['Age only (logistic)', 'AUROC']:.3f}.",
]
if "temporal" in RESULTS:
    lines.append("- Temporal validation AUROC: " + ", ".join(f"{m} {v['AUROC']:.3f}" for m, v in RESULTS["temporal"].items()) + ".")
if "unified" in RESULTS:
    top = RESULTS["unified"][0]
    lines.append(f"- Unified comparison: best model {top['Model']} ({top['Family']}), AUROC {top['AUROC']:.3f} on the shared evaluation set.")
lines.append(f"- LLM engine: {ENGINE}. Models run: {', '.join(LLM_PRED) or 'none'}.")
display(Markdown("\n".join(lines)))
print(f"\nAll figures: {FIG.resolve()}\nAll tables:  {TAB.resolve()}")

# %% [Cell 67]
# Zip the whole output folder with a time stamp, so every run can be traced later.
import shutil
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
archive = shutil.make_archive(str(OUT.resolve().parent / f"{OUT.name}_{stamp}"), "zip", root_dir=OUT)
size_mb = Path(archive).stat().st_size / 1e6
print(f"Archive: {archive} ({size_mb:.1f} MB)")
try:
    from google.colab import files   # only available in Colab
    files.download(archive)
except ImportError:
    pass
