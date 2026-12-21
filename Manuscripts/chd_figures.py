"""Native Word figures for the six CHD v7 manuscripts.

Each figure function returns a list of panels for chd_wordcharts.Charts:
    ("chart", chart_xml, xlsx_bytes, width_in, height_in, name)   native chart, data editable in Word
    ("shapes", Group, name)                                         editable shape diagram
Numbers come from outputs_v7/tables (pipeline tables) and outputs_v7/figure_data (curve data the pipeline
exports for plotting). Nothing is typed in by hand.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from chd_wordcharts import xy_chart, bar_chart, new_group, PALETTE

BASE = Path(__file__).resolve().parents[1]
OUT_V7 = BASE / "Outputs-Tables-Figures-Models" / "outputs_v7"
TAB = OUT_V7 / "tables"
FD = OUT_V7 / "figure_data"

BLUE, RED, GREY, ORANGE, GREEN, PURPLE = "2E86C1", "C0392B", "7F8C8D", "E67E22", "27AE60", "8E44AD"
FAMILY_COLOURS = {"Classical ML": BLUE, "Open-weight LLM": RED, "Ensemble": GREEN}
W1, W2, H2 = 6.4, 3.2, 2.9      # page-wide panel width; half-width panel width and height


def fd(name):
    """Read one figure-data CSV written by the pipeline (Cell 63); stop with a clear message if it is missing."""
    p = FD / name
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: rerun run_chd_v7.py (Cell 63 exports figure data)")
    return pd.read_csv(p)


def chart(spec, w, h, name):
    """Package a chart (XML and embedded workbook) as one figure panel of the given size in inches."""
    xml, xlsx = spec
    return ("chart", xml, xlsx, w, h, name)


def _ci(col):
    """Split a column of 'low-high' interval strings into arrays of lower and upper limits."""
    lo_hi = col.str.split("-", expand=True).astype(float)
    return lo_hi[0].values, lo_hi[1].values


# ============================================================================ methodology diagrams (shapes)
def _flow(title_boxes, foot=None, width=6.5, box_h=1.05, top_title=None):
    """Left-to-right flow of boxes: title_boxes = [(heading, [detail lines])]."""
    n = len(title_boxes)
    gap = 0.22
    bw = (width - gap * (n - 1)) / n
    y0 = 0.45 if top_title else 0.05
    h = y0 + box_h + (0.45 if foot else 0.1)
    g = new_group(width, h)
    if top_title:
        g.text(0, 0.02, width, 0.35, [(top_title, dict(sz=8, bold=True, color="102A43"))])
    for i, (head, lines) in enumerate(title_boxes):
        x = i * (bw + gap)
        g.box(x, y0, bw, box_h, [(head, dict(sz=7, bold=True, color="102A43"))]
              + [(ln, dict(sz=6, color="334E68")) for ln in lines], fill="F4F7FA" if i % 2 else "FFFFFF",
              line="627D98")
        if i < n - 1:
            g.arrow(x + bw + 0.02, y0 + box_h / 2, x + bw + gap - 0.02, y0 + box_h / 2, color="486581")
    if foot:
        g.text(0, y0 + box_h + 0.08, width, 0.32, [(foot, dict(sz=6, italic=True, color="486581"))])
    return g


def design_p1(summary):
    """Methodology diagram for Paper 1 (cohort, leakage audit, benchmark, checks), as editable shapes."""
    g = _flow([
        ("NHANES cohort", [f"{summary['n']:,} adults, 9 cycles", f"{summary['cases']:,} CHD cases "
                           f"({summary['prevalence']:.1%})", f"{len(summary['predictors'])} routine predictors"]),
        ("Leakage audit", ["NearMiss-2 before vs", "after the split", "natural-prevalence test"]),
        ("Leakage-free CV", ["5-fold stratified", "all preprocessing", "fit inside folds"]),
        ("Seven model families", ["age only, L2/LASSO LR,", "RF, HGB, MLP, XGBoost", "bootstrap 95% CIs"]),
        ("Evaluation", ["discrimination, calibration,", "net benefit, subgroups,", "reverse causation, temporal"]),
    ], foot="Identifiers excluded from modelling; the same folds and seed (2095) for every model.")
    return [("shapes", g, "Study design")]


def design_p2(model_names, eff, topk):
    """Methodology diagram for Paper 2: the four LLM experiments and their classical references."""
    lr = eff.xs("Logistic regression (L2)", level=0)[("AUROC (eval set)", "mean")]
    t = topk.set_index(["Learner", "Ranking"])
    cp = t.loc[("Logistic regression", "Clinical prior (analyst)"), "4"]
    la = t.loc[("Logistic regression", "LASSO"), "4"]
    width, g = 6.5, None
    g = new_group(width, 3.55)
    g.box(0.1, 0.05, width - 0.2, 0.72, [
        ("Reference baseline: leakage-free classical ML on NHANES", dict(sz=7.5, bold=True, color="102A43")),
        ("Learning curves (L2 logistic regression, XGBoost) | data-driven and clinical variable rankings",
         dict(sz=6, color="334E68")),
        ("Age-adjusted associations with reverse-causation signatures | TreeSHAP attributions",
         dict(sz=6, color="334E68"))], fill="EBF3FA", line="1B5E99")
    g.text(0, 0.8, width, 0.3, [(f"Four experiments ({', '.join(model_names)})",
                                 dict(sz=6.5, bold=True, color="102A43"))])
    subs = [("A. Prediction", ["serialized participant", "0, 8, 16, 32 shots", "verbalized and P(Yes)"],
             [f"LR, 100 rows: {lr.loc[100]:.3f}", f"LR, 1,000 rows: {lr.loc[1000]:.3f}"]),
            ("B. Variable selection", ["name and unit only", "top-k test AUROC"],
             [f"clinical prior: {cp:.3f} (k=4)", f"LASSO: {la:.3f} (k=4)"]),
            ("C. Causal critique", ["21 observed associations", "5 categories", "Cohen's kappa"],
             ["cholesterol, pulse, BP:", "reverse-causation traps"]),
            ("D. Faithfulness", ["explain with or without", "SHAP; claims scored", "against TreeSHAP"],
             ["low cholesterol raises", "the model's risk"])]
    bw, gap = 1.5, (width - 4 * 1.5) / 5
    for i, (head, body, ref) in enumerate(subs):
        x = gap + i * (bw + gap)
        g.arrow(x + bw / 2, 1.1, x + bw / 2, 1.3, color="486581")
        g.box(x, 1.32, bw, 0.95, [(head, dict(sz=7, bold=True, color="102A43"))]
              + [(b, dict(sz=6, color="334E68")) for b in body], line="627D98")
        g.arrow(x + bw / 2, 2.29, x + bw / 2, 2.47, color="486581")
        g.box(x, 2.49, bw, 0.7, [("Baseline reference", dict(sz=6.5, bold=True, color="243B53"))]
              + [(r, dict(sz=6, color="486581")) for r in ref], fill="F8FAFC", line="829AB1")
    g.text(0, 3.22, width, 0.3, [("Deterministic decoding (bf16); responses cached; shared 400-participant test set; "
                                  "claim extractor Phi-4-mini-instruct, checked with Llama-3.1-8B-Instruct.", dict(sz=6, italic=True, color="486581"))])
    return [("shapes", g, "Four-experiment design")]


def design_p3():
    """Methodology diagram for Experiment A of Paper 2 (evaluation set, prompts, scoring, anchoring, diagnostics)."""
    g = _flow([
        ("Evaluation set", ["400 test participants", "100 cases, 300 controls", "48 predictors as text"]),
        ("Prompt", ["k = 0, 8, 16, 32", "balanced examples", "from the training split"]),
        ("Scoring", ["stated probability (0-100)", "next-token P(Yes)/", "(P(Yes)+P(No))"]),
        ("Anchoring", ["AUROC vs L2 LR and", "XGBoost learning", "curves (100-10,000 rows)"]),
        ("Diagnostics", ["stacking with XGBoost", "score drivers (Spearman)", "Yes/No probability mass"]),
    ], foot="Four open-weight models, greedy decoding, every response cached by prompt hash.")
    return [("shapes", g, "Experiment A protocol")]


def design_p4():
    """Methodology diagram for Experiment B of Paper 2 (variable scoring, rankings, top-k evaluation)."""
    g = _flow([
        ("48 predictors", ["label and unit only", "no patient records"]),
        ("LLM scoring", ["importance 0-10", "with a short reason", "one prompt per variable"]),
        ("Rankings", ["4 LLMs vs LASSO, MI,", "GBM importance,", "univariate AUROC, clinical"]),
        ("Top-k models", ["k = 2 to 20", "L2 LR and XGBoost", "trained on training split"]),
        ("Comparison", ["test AUROC by k", "rank of biased and", "reverse-causation variables"]),
    ])
    return [("shapes", g, "Experiment B protocol")]


def design_p5():
    """Methodology diagram for Experiment C of Paper 2 (associations, critique, categories, agreement)."""
    g = _flow([
        ("21 associations", ["age-adjusted OR", "with 95% CI", "from NHANES"]),
        ("LLM critique", ["one prompt each", "JSON category", "and reason"]),
        ("5 categories", ["risk factor, reverse", "causation, confounded,", "detection bias, null"]),
        ("Reference", ["analyst labels", "(provisional)"]),
        ("Agreement", ["Cohen's kappa", "raw agreement", "cholesterol check"]),
    ])
    return [("shapes", g, "Experiment C protocol")]


def design_p6():
    """Methodology diagram for Experiment D of Paper 2 (participants, SHAP, explanations, claim scoring)."""
    g = _flow([
        ("40 participants", ["stratified test", "sample"]),
        ("XGBoost + SHAP", ["leakage-free model", "exact TreeSHAP", "per variable"]),
        ("Explanations", ["grounded (top SHAP)", "ungrounded (record", "and risk only)"]),
        ("Claim extraction", ["two extractors", "(variable, direction)", "tuples"]),
        ("Scoring vs SHAP", ["top-5 precision, top-3", "recall, direction,", "unsupported claims"]),
    ], foot="A deterministic template explanation is scored the same way as a reference.")
    return [("shapes", g, "Experiment D protocol")]


# ============================================================================ Paper 1 results
def fig_nearmiss(summary):
    """Bar charts showing how NearMiss-2 changes the controls for the most distorted variable."""
    var = summary["nearmiss_most_distorted"]["variable"]
    d = pd.read_csv(TAB / "02_nearmiss_most_distorted.csv").set_index("Group").reindex(
        ["All controls", "NearMiss-2 controls", "Cases"])
    a = bar_chart(f"A. {var}: controls kept by NearMiss-2", list(d.index),
                  [dict(name="Median (IQR)", values=d["50%"].tolist(), err_lo=d["25%"].tolist(),
                        err_hi=d["75%"].tolist(), point_colours=[BLUE, ORANGE, RED])], var, legend=False)
    c = fd("fig02b_nearmiss_correlations.csv").iloc[::-1]
    b = bar_chart("B. Correlations most distorted by resampling", c["Variable"].tolist(),
                  [dict(name="Full data", values=c["Full data"].tolist(), colour=GREY),
                   dict(name="After NearMiss-2", values=c["After NearMiss-2"].tolist(), colour=ORANGE)],
                  "Pearson correlation with CHD", horizontal=True, fmt="0.0")
    return [chart(a, W2 - 0.3, H2 + 0.6, "NearMiss A"), chart(b, W2 + 0.3, H2 + 0.6, "NearMiss B")]


def fig_roc_pr():
    """Out-of-fold ROC and precision-recall curves for the classical benchmark."""
    s = fd("fig04_summary.csv").set_index("Model")
    roc, pr = fd("fig04a_roc.csv"), fd("fig04b_pr.csv")
    models = list(s.index)
    a = xy_chart("A. ROC (out-of-fold)", [dict(name=f"{m} ({s.loc[m, 'AUROC']:.3f})", x=roc["FPR"], y=roc[m],
                                              width=1.2) for m in models]
                 + [dict(name="Chance", x=[0, 1], y=[0, 1], colour=GREY, dash="dash", width=0.8)],
                 "False positive rate", "True positive rate", (0, 1), (0, 1), x_fmt="0.0", y_fmt="0.0")
    prev = float(s["Prevalence"].iloc[0])
    b = xy_chart("B. Precision-recall (out-of-fold)", [dict(name=f"{m} ({s.loc[m, 'AUPRC']:.3f})", x=pr["Recall"],
                                                            y=pr[m], width=1.2) for m in models]
                 + [dict(name=f"Prevalence ({prev:.3f})", x=[0, 1], y=[prev, prev], colour=GREY, dash="dash",
                         width=0.8)],
                 "Recall", "Precision", (0, 1), (0, 1), x_fmt="0.0", y_fmt="0.0")
    return [chart(a, W2, H2 + 0.9, "ROC"), chart(b, W2, H2 + 0.9, "PR")]


def fig_calibration_dca():
    """Calibration (reliability) curves and decision-curve net benefit."""
    cal, dca = fd("fig06a_calibration.csv"), fd("fig06b_dca.csv")
    models = list(dict.fromkeys(cal["Model"]))
    a = xy_chart("A. Reliability (deciles of risk)",
                 [dict(name=m, x=cal.loc[cal.Model == m, "Mean predicted"], y=cal.loc[cal.Model == m, "Observed"],
                       marker="circle", marker_size=4, width=1.2) for m in models]
                 + [dict(name="Ideal", x=[0, 0.6], y=[0, 0.6], colour=GREY, dash="dash", width=0.8)],
                 "Mean predicted risk", "Observed proportion with CHD", (0, 0.6), (0, 0.6), x_fmt="0.0", y_fmt="0.0")
    ymax = float(dca["Treat all"].max()) + 0.005
    b = xy_chart("B. Decision curves", [dict(name=m, x=dca["Threshold"], y=dca[m], width=1.2) for m in models]
                 + [dict(name="Treat all", x=dca["Threshold"], y=dca["Treat all"], colour=GREY, dash="sysDot"),
                    dict(name="Treat none", x=dca["Threshold"], y=dca["Treat none"], colour="000000", width=0.8)],
                 "Risk threshold", "Net benefit", (0, 0.4), (-0.01, round(ymax, 3)), x_fmt="0.0", y_fmt="0.00")
    return [chart(a, W2, H2 + 0.8, "Calibration"), chart(b, W2, H2 + 0.8, "Decision curves")]


def fig_associations():
    """Age-adjusted odds ratios with 95% CI for every predictor."""
    a = pd.read_csv(TAB / "08_age_adjusted_associations.csv")
    a = a[a["Variable"] != "Age"].sort_values("OR", ascending=False)       # largest at the bottom of the bars
    lab = (a["Variable"] + " (" + a["Contrast"] + ")").tolist()
    cols = [BLUE if u < 1 else RED if l > 1 else GREY for l, u in zip(a["Lower"], a["Upper"])]
    forest = bar_chart("A. Age-adjusted odds ratios (log scale; bars start at OR = 1)", lab,
                       [dict(name="OR (95% CI)", values=a["OR"].tolist(), err_lo=a["Lower"].tolist(),
                             err_hi=a["Upper"].tolist(), point_colours=cols)],
                       "Odds ratio", horizontal=True, value_range=(0.1, 100), log=True, cross_at=1, fmt="0.0#", legend=False, gap=40,
                       cat_font=600)
    panels = [chart(forest, W1, min(8.4, max(3.2, 0.17 * len(a) + 1.0)), "Odds ratios")]
    band = fd("fig08b_by_age_band.csv")
    for v, letter in [("Total-Cholesterol", "B"), ("X60-sec-pulse", "C")]:
        x = band[band["Variable"] == v]
        label, unit = x["Label"].iat[0], x["Unit"].iat[0]
        cats = list(dict.fromkeys(x["Age band"]))
        sers = []
        for st, col in [("No CHD", BLUE), ("CHD", RED)]:
            y = x[x["Status"] == st].set_index("Age band").reindex(cats)
            sers.append(dict(name=f"{st}, median (IQR)", values=y["Median"].tolist(), err_lo=y["Q1"].tolist(),
                             err_hi=y["Q3"].tolist(), colour=col))
        panels.append(chart(bar_chart(f"{letter}. {label} by age band", cats, sers, f"{label} ({unit})",
                                      value_range=(0, None)),
                            W2, H2, f"{label} by age band"))
    return panels


def fig_temporal():
    """CHD prevalence by survey cycle and AUROC on later held-out cycles."""
    c = fd("fig09a_cycles.csv")
    a = bar_chart("A. CHD prevalence by survey cycle", c["Survey cycle"].tolist(),
                  [dict(name="Prevalence", values=c["prevalence"].tolist(),
                        point_colours=[BLUE if s == "Training" else ORANGE for s in c["Split"]])],
                  "CHD prevalence", fmt="0%", legend=False)
    cal = fd("fig09b_calibration.csv")
    b = xy_chart("B. Calibration on the later cycles",
                 [dict(name=m, x=cal.loc[cal.Model == m, "Mean predicted"], y=cal.loc[cal.Model == m, "Observed"],
                       marker="circle", marker_size=4, width=1.2) for m in dict.fromkeys(cal["Model"])]
                 + [dict(name="Ideal", x=[0, 0.6], y=[0, 0.6], colour=GREY, dash="dash", width=0.8)],
                 "Mean predicted risk", "Observed proportion", (0, 0.6), (0, 0.6), x_fmt="0.0", y_fmt="0.0")
    return [chart(a, W2, H2 + 0.3, "Prevalence by cycle"), chart(b, W2, H2 + 0.3, "Temporal calibration")]


# ============================================================================ Papers 2-6 results
def fig_unified():
    """AUROC with 95% CI for every model on the shared set, and ROC of the best model per family."""
    u = pd.read_csv(TAB / "16a_unified_leaderboard.csv").sort_values("AUROC")
    lo, hi = _ci(u["AUROC 95% CI"])
    a = bar_chart("A. AUROC on the shared evaluation set (95% CI; bars start at 0.5)", u["Model"].tolist(),
                  [dict(name="AUROC", values=u["AUROC"].tolist(), err_lo=list(lo), err_hi=list(hi),
                        point_colours=[FAMILY_COLOURS.get(f, GREY) for f in u["Family"]])],
                  "AUROC", horizontal=True, value_range=(0.2, 1.0), cross_at=0.5, fmt="0.0", legend=False, gap=35,
                  cat_font=600)
    r = fd("fig16b_roc_best_per_family.csv")
    cols = [c for c in r.columns if c != "FPR"]
    b = xy_chart("B. ROC of the best model in each family", [dict(name=c, x=r["FPR"], y=r[c]) for c in cols]
                 + [dict(name="Chance", x=[0, 1], y=[0, 1], colour=GREY, dash="dash", width=0.8)],
                 "False positive rate", "True positive rate", (0, 1), (0, 1), x_fmt="0.0", y_fmt="0.0")
    return [chart(a, W1, 0.2 * len(u) + 1.0, "Unified AUROC"), chart(b, 4.2, 3.4, "Best ROC per family")]


def fig_sample_efficiency(eff, pred):
    """Classical learning curves with every LLM configuration placed at its number of examples."""
    sers = []
    for i, (m, g) in enumerate(eff.groupby(level=0)):
        g = g.droplevel(0)
        sers.append(dict(name=f"{m} (mean of 5)", x=g.index.tolist(), y=g[("AUROC (eval set)", "mean")].tolist(),
                         colour=[BLUE, GREEN, PURPLE][i % 3], marker="circle", marker_size=4))
    marks = {"yes_no": "star", "verbalized": "square"}
    reds = ["C0392B", "E67E22", "8E44AD", "7F8C8D"]
    for j, m in enumerate(dict.fromkeys(pred["Model"])):
        for mode in ["yes_no", "verbalized"]:
            p = pred[(pred["Model"] == m) & (pred["Mode"] == mode)].dropna(subset=["AUROC"])
            if len(p):
                sers.append(dict(name=f"{m} ({'P(Yes)' if mode == 'yes_no' else 'stated'})",
                                 x=[(k if k > 0 else 5) for k in p["Shots"]], y=p["AUROC"].tolist(),
                                 colour=reds[j % 4], marker=marks[mode], marker_size=6, line=False))
    c = xy_chart(None, sers, "Labelled examples (log scale; LLM zero-shot plotted at 5)", "AUROC (evaluation set)",
                 (5, 50000), (0.2, 0.9), x_log=True, x_fmt="#,##0", y_fmt="0.00")
    return [chart(c, W1, 4.2, "Sample efficiency")]


def fig_topk(topk):
    """Top-k test AUROC by ranking method, one panel per learner."""
    panels = []
    ks = [c for c in topk.columns if c not in ("Learner", "Ranking")]
    for letter, learner in zip("AB", list(dict.fromkeys(topk["Learner"]))):
        t = topk[topk["Learner"] == learner]
        sers = []
        for i, (_, r) in enumerate(t.iterrows()):
            name = r["Ranking"]
            llm = name.startswith("LLM-Select")
            sers.append(dict(name=name, x=[int(k) for k in ks], y=[r[k] for k in ks],
                             colour=GREY if name.startswith("Random") else None,
                             dash="dash" if name.startswith("Random") else None,
                             width=2.0 if llm or name.startswith("Clinical") else 1.0,
                             marker="circle", marker_size=3))
        panels.append(chart(xy_chart(f"{letter}. {learner}", sers, "Number of variables (k)", "Test AUROC",
                                     (0, 21), (0.55, 0.9), y_fmt="0.00", x_major=5), W2, H2 + 1.2, learner))
    return panels


def fig_small_sample(ss):
    """Mean test AUROC by training size: top-10 rankings (A) and models on all 48 variables (B), with age alone."""
    m, full = ss["means10"], ss["full48"]
    cols = {"Language models (mean of 4)": RED, "LASSO": BLUE, "Univariate AUROC": GREEN, "Clinical prior": PURPLE,
            "Random": ORANGE}

    def line(name, y, colour, **kw):
        """One line series for the small-sample chart."""
        return dict(name=name, x=[int(n) for n in y.index], y=y.tolist(), colour=colour, width=1.5, **kw)

    age = line("Age only", m["Age only"], GREY, dash="dash")
    a = [line(c, m[c], col, marker="circle", marker_size=4) for c, col in cols.items()] + [age]
    b = [line(c, full[c], col, marker="circle", marker_size=4)
         for c, col in zip(full.columns, [GREEN, BLUE, RED])] + [age]
    kw = dict(x_range=(10, 100000), x_log=True, x_fmt="#,##0", y_fmt="0.00")
    return [chart(xy_chart("A. Top-10 variables", a, "Training rows (log scale)", "Test AUROC", y_range=(0.6, 0.9), **kw),
                  W2, H2 + 0.8, "Small-sample top 10"),
            chart(xy_chart("B. All 48 variables", b, "Training rows (log scale)", "Test AUROC", y_range=(0.6, 0.9), **kw),
                  W2, H2 + 0.8, "Small-sample all variables")]


def fig_critic_prompts(cs):
    """Cohen's kappa by prompt and model, with 95% bootstrap intervals."""
    sm, order = cs["summary"], cs["models"]
    sers = [dict(name=lab, values=[sm.loc[(m, arm), "Kappa"] for m in order],
                 err_lo=[sm.loc[(m, arm), "Kappa lo"] for m in order],
                 err_hi=[sm.loc[(m, arm), "Kappa hi"] for m in order], colour=col)
            for arm, lab, col in [("original", "Original prompt", GREY), ("definitions", "Definitions only", BLUE),
                                  ("structured", "Structured prompt", RED)]]
    return [chart(bar_chart(None, order, sers, "Cohen's kappa (95% interval)", value_range=(-0.4, 0.8), fmt="0.0"),
                  W1, 3.4, "Kappa by prompt")]


def rank_agreement(rank_all):
    """Spearman agreement between rankings (shown as a shaded table)."""
    r = rank_all.set_index(rank_all.columns[0]) if rank_all[rank_all.columns[0]].dtype == object else rank_all
    c = r.corr(method="spearman")
    short = {n: n.replace("LLM-Select: ", "LLM: ").replace("Gradient boosting importance", "GBM importance")
             .replace("Clinical prior (analyst)", "Clinical prior").replace("Mutual information", "Mutual info.")
             for n in c.columns}
    return c.rename(index=short, columns=short)


def fig_shap():
    """Mean absolute SHAP value per variable, coloured by the direction of its effect."""
    s = fd("fig11_shap_importance.csv").head(18).iloc[::-1]
    d = s["Direction (corr of value with SHAP)"]
    cols = [RED if v > 0.1 else BLUE if v < -0.1 else GREY for v in d.fillna(0)]
    c = bar_chart("Mean |SHAP| (red: higher value raises risk; blue: lowers it; grey: mixed)",
                  [f.replace("cat__", "").replace("num__", "") for f in s["Feature"]],
                  [dict(name="Mean |SHAP|", values=s["Mean |SHAP|"].tolist(), point_colours=cols)],
                  "Mean |SHAP value| (log-odds)", horizontal=True, fmt="0.00", legend=False, gap=35)
    return [chart(c, W1, 4.6, "SHAP importance")]


def fig_faithfulness(faith):
    """Faithfulness metrics of grounded and ungrounded explanations for each model."""
    f = faith[faith["Condition"] != "reference"]
    cats = (f["Generator"] + " / " + f["Condition"]).tolist()
    metrics = ["Claim precision (top 5)", "Top-3 recall", "Direction accuracy", "Unsupported claims"]
    c = bar_chart(None, cats, [dict(name=m, values=f[m].tolist(), colour=[BLUE, GREEN, PURPLE, RED][i])
                               for i, m in enumerate(metrics)],
                  "Mean over participants", value_range=(0, 1), fmt="0.0")
    return [chart(c, W1, 3.6, "Explanation faithfulness")]


def load_summary():
    """Read results_summary.json written by the pipeline."""
    return json.loads((OUT_V7 / "results_summary.json").read_text())
