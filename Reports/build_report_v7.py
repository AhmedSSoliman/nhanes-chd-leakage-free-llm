#!/usr/bin/env python3
"""Build the CHD v7 project report (Word) from outputs_v7.

Every number is read from outputs_v7/tables, outputs_v7/diagnostics and results_summary.json; charts are saved
as images, with an editable copy in editable_figures/, built with the same helpers as the v7 manuscripts. Regenerate after each
pipeline run; do not edit the docx by hand.
"""
import json
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "Manuscripts"))
import build_all_manuscripts_v7 as B  # noqa: E402
import chd_figures as F  # noqa: E402

OUT = BASE / "Outputs-Tables-Figures-Models" / "outputs_v7"
KAPPA = "Cohen's kappa"
TAB, DIAG = OUT / "tables", OUT / "diagnostics"
DOCX = BASE / "Reports" / "CHD Project Report Leakage-Free ML and Open-Weight LLMs (v7 run).docx"


NICE = {"Total-Cholesterol": "total cholesterol", "X60-sec-pulse": "resting pulse", "Platelet-count": "platelet count",
        "HDL": "HDL cholesterol", "Lymphocyte": "lymphocyte share", "Creatinine": "creatinine",
        "Triglycerides": "triglycerides", "Systolic": "systolic pressure", "Diastolic": "diastolic pressure"}


def nice(v):
    """Readable name for a variable: the report's own label if it has one, else the column name in words."""
    return NICE.get(v, v.replace("-", " ").lower())


def t(name, **kw):
    """Read one pipeline result table from outputs_v7/tables."""
    return pd.read_csv(TAB / name, **kw)


def ci(s):
    """Write an interval such as '0.80-0.85' as '0.80 to 0.85'."""
    return s.replace("-", " to ") if isinstance(s, str) and s.count("-") == 1 else s


def rng(vals, fmt="{:.2f}"):
    """Format the non-missing values as 'low to high'."""
    vals = [v for v in vals if pd.notna(v)]
    return f"{fmt.format(min(vals))} to {fmt.format(max(vals))}"


def P(doc, text, bold_lead=None):
    """Add a paragraph, optionally starting with a bold lead-in phrase."""
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    p.add_run(text)
    return p


def main():
    """Build the v7 project report from the pipeline outputs and save it in Reports/."""
    s = json.loads((OUT / "results_summary.json").read_text())
    proto = t("03_protocol_comparison.csv", index_col=0)
    bench = t("04_benchmark_leaderboard.csv", index_col=0)
    imb = t("06_imbalance_strategies.csv")
    imb["Strategy"] = imb["Strategy"].fillna("None")
    sub = t("07_subgroup_performance.csv")
    assoc = t("08_age_adjusted_associations.csv")
    temp = t("10b_temporal_validation.csv").set_index("Model")
    eff = t("12a_sample_efficiency_classical.csv", header=[0, 1], index_col=[0, 1])
    pred = t("12b_llm_prediction.csv")
    stack = t("12c_llm_stacking.csv", index_col=0)["AUROC"]
    drv = t("12d_llm_score_drivers.csv")
    rank_all = t("13b_feature_rankings_all.csv")
    topk = t("13d_topk_auroc.csv")
    biased = t("13e_rank_of_biased_variables.csv", index_col=0)
    ref = t("14a_causal_reference_labels.csv")
    critic = t("14b_causal_critic.csv")
    crit = t("14c_causal_critic_agreement.csv", index_col=0)
    faith = t("15a_explanation_faithfulness.csv")
    uni = t("16a_unified_leaderboard.csv")
    port = t("17c_portable_export_check.csv")
    manifest = json.loads((OUT / "models" / "llm_manifest.json").read_text())
    rs = pd.read_csv(DIAG / "random_shots_summary.csv")
    mass = pd.read_csv(DIAG / "yesno_mass_summary.csv")
    models = [m["name"] for m in manifest["models"]]
    ss = B.small_sample_facts(DIAG)
    s10 = ss["means10"]
    cs = B.critic_facts(DIAG)
    of = B.outcome_facts()

    lr, xg = bench.loc["Logistic regression (L2)"], bench.loc["XGBoost"]
    orig, nm = proto.iloc[0], proto.iloc[1]
    u = uni.set_index("Model")
    lr_u = u.loc["Logistic regression (L2)", "AUROC"]
    llm_u = uni[uni["Family"].str.contains("LLM")].sort_values("AUROC", ascending=False)
    best_llm = llm_u.iloc[0]
    lr100 = eff.xs("Logistic regression (L2)", level=0)[("AUROC (eval set)", "mean")].loc[100]
    yn = pred[pred["Mode"] == "yes_no"]
    inv_model = yn[yn["AUROC"] < 0.5]["Model"].mode().iat[0]
    inv = yn[yn["Model"] == inv_model].set_index("Shots")["AUROC"]
    rs_inv = rs[rs["Model"] == inv_model]
    rs_oth = rs[rs["Model"] != inv_model]
    shift = (rs_oth["AUROC (per-participant sets)"] - rs_oth["AUROC (fixed set)"]).abs().max()
    m_inv, m_oth = mass[mass["Model"] == inv_model], mass[mass["Model"] != inv_model]
    a = assoc.set_index("Variable")
    g, ug = faith[faith["Condition"] == "grounded"], faith[faith["Condition"] == "ungrounded"]
    tk = topk.set_index(["Learner", "Ranking"])
    lr_tk = tk.loc["Logistic regression"]
    llm_rows = [r for r in lr_tk.index if r.startswith("LLM-Select")]
    rev = ref.loc[ref["Reference"] == "reverse_causation", "Variable"]
    n_rev = len(rev)
    rc_hits = {m: int((critic.loc[critic["Reference"] == "reverse_causation", m] == "reverse_causation").sum())
               for m in models if m in critic.columns}
    shots_max = int(pred["Shots"].max())

    doc = B.init_doc("CHD Project Report: Leakage-Free ML and Open-Weight LLMs (v7 run)", None, authors="")
    st = doc._chd

    # ------------------------------------------------------------------ opening and summary
    P(doc, f"On {s['n']:,} NHANES adults ({s['prevalence']:.2%} with CHD), routine variables detect prevalent CHD "
           f"with an AUROC of {xg['AUROC']:.3f}, and this holds on later survey cycles and under a broader definition of "
           f"the outcome. The earlier {orig['Accuracy']:.0%} accuracy came from resampling before the split. Small "
           "open-weight LLMs add no predictive value.")
    B.add_heading(doc, "Summary", 2)
    P(doc, f"The v7 run is complete for the classical analysis and for all four language models ({', '.join(models)}) "
           f"in all four LLM experiments, including 32-shot prompts. Two follow-up diagnostics examine the "
           f"{inv_model} few-shot result, and two further analyses test whether the definition of CHD or the NHANES survey "
           "weights change the conclusions.")
    wf = B.weights_facts()
    wl = [wf["models"].loc[(m, "weighted")] for m in ("XGBoost", "Logistic regression (L2)")]
    q = pd.DataFrame([
        ["Was the earlier accuracy real?", "No; it came from NearMiss resampling before the split",
         f"Same resampling at natural prevalence: AUROC {nm['AUROC']:.3f}, precision {nm['Precision']:.3f}"],
        ["How well do routine NHANES variables detect CHD?", "Good discrimination, modest precision",
         f"XGBoost AUROC {xg['AUROC']:.3f} ({ci(xg['AUROC 95% CI'])}), AUPRC {xg['AUPRC']:.3f}"],
        ["Is gradient boosting better than logistic regression?", "Not detectably",
         f"Paired difference {u.loc['XGBoost', 'Delta AUROC vs logistic']:+.3f} "
         f"({u.loc['XGBoost', 'Delta 95% CI']}), p = {u.loc['XGBoost', 'p (vs logistic)']:.2f}"],
        ["Do imbalance corrections help?", "No; they distort risk",
         "Mean predicted risk " + rng(imb.loc[imb["Strategy"].isin(["Class weighting", "Random undersampling (1:1)"]),
                                              "Mean predicted risk"], "{:.0%}")
         + f" against {s['prevalence']:.1%} observed"],
        ["Does the model hold on later cycles?", "Yes for ranking; the intercept drifts",
         f"AUROC {temp.loc['Logistic regression (L2)', 'AUROC']:.3f} (LR) and {temp.loc['XGBoost', 'AUROC']:.3f} "
         "(XGBoost) on 2011 to 2016"],
        ["Do the results depend on how CHD is defined?", "No; the main findings hold",
         f"With heart attack and angina added ({of['broad']['cases']:,} cases): XGBoost AUROC "
         f"{of['broad']['xgb']['AUROC']:.3f}, logistic regression {of['broad']['lr']['AUROC']:.3f}"],
        ["Do the survey weights change the results?", "Not the ranking; the calibration ordering changes",
         f"Weighted AUROC: XGBoost {wl[0]['AUROC']:.3f}, LR {wl[1]['AUROC']:.3f}; slope {wl[0]['Calibration slope']:.3f} "
         f"(XGBoost) and {wl[1]['Calibration slope']:.3f} (LR)"],
        ["Do some predictors reflect treatment?", "Probably; medication was not measured",
         f"Total cholesterol OR {a.loc['Total-Cholesterol', 'OR']:.2f} per SD; pulse "
         f"{a.loc['X60-sec-pulse', 'OR']:.2f}; systolic {a.loc['Systolic', 'OR']:.2f}"],
        ["Are small LLMs useful predictors?", "Worth about 100 labelled patients",
         f"Best LLM AUROC {best_llm['AUROC']:.3f} vs LR {lr_u:.3f} (p {best_llm['p (vs logistic)']})"],
        ["Do LLMs add to classical models?", "No",
         f"Stack with LLMs {u.loc['Stacked ensemble (classical + LLMs)', 'AUROC']:.3f} vs classical stack "
         f"{u.loc['Stacked ensemble (classical only)', 'AUROC']:.3f}"],
        ["Do few-shot examples help?", "No; they can erase the signal",
         f"{inv_model} P(Yes): {inv.loc[0]:.3f} at 0 shots, {rng(rs_inv['AUROC (per-participant sets)'], '{:.3f}')} "
         f"with per-participant examples"],
        ["Do LLMs pick good variables?", "Nearly as well as LASSO",
         f"Top 10, logistic: LLMs {rng(lr_tk.loc[llm_rows, '10'], '{:.3f}')}, LASSO {lr_tk.loc['LASSO', '10']:.3f}"],
        ["Do LLM rankings help with few labelled rows?", "Better than LASSO, not better than age alone",
         f"Top 10, 100 rows: LLMs {s10.loc[100, 'Language models (mean of 4)']:.3f}, LASSO {s10.loc[100, 'LASSO']:.3f}, "
         f"clinical prior {s10.loc[100, 'Clinical prior']:.3f}, age only {s10.loc[100, 'Age only']:.3f}"],
        ["Do LLMs spot reverse causation?", "No",
         f"Kappa {rng(crit[KAPPA])}; at most {max(rc_hits.values())} of {n_rev} "
         "reverse-causation items"],
        ["Does a better prompt fix the causal critique?", "Partly, and not reliably",
         f"Structured prompt: kappa {rng(cs['main'])}; gain meets the criterion for {len(cs['improved'])} of "
         f"{len(cs['models'])} models; same label in all {len(cs['orders'])} category orders for {cs['stable'].min()} to "
         f"{cs['stable'].max()} of {cs['n']} items"],
        ["Are LLM explanations faithful?", "Only when given SHAP",
         f"Top-5 precision {rng(g['Claim precision (top 5)'])} grounded, {rng(ug['Claim precision (top 5)'])} ungrounded"],
        ["Is the model ready for hardware?", "Yes, in exported form",
         f"{int(port['Constants'].iloc[0])} constants; float32 max difference "
         f"{port['Max |difference|, float32'].max():.1e}"],
    ], columns=["Question", "Answer", "Key number"])
    B.add_df_table(doc, q, "Main questions and answers.", max_rows=len(q))

    # ------------------------------------------------------------------ data
    B.add_heading(doc, "Data and cleaning", 2)
    t1 = t("01_table_one.csv")
    age = t1[t1["Variable"] == "Age"].iloc[0]
    lab = of["lab"]
    P(doc, f"The file pools nine NHANES cycles (1999 to 2016) and holds {s['n']:,} adults, of whom {s['cases']:,} "
           f"({s['prevalence']:.2%}) report that a doctor or other health professional has told them they had CHD "
           f"(NHANES item MCQ160C). After cleaning, {len(s['predictors'])} predictors remain. Because the outcome is "
           "prevalent, self-reported disease, the task is to detect existing CHD and the results do not predict future "
           "events. Survey weights are not in the file; a sensitivity analysis adds them from the public CDC files.")
    P(doc, f"We matched the file to the public CDC questionnaire and demographic files on the participant identifier. "
           f"The CHD label, age and sex agreed for all {int(lab['participants']):,} participants. The nine cycles contain "
           f"{int(lab['adults in NHANES']):,} adults aged 20 years or older, and the {int(lab['adults left out']):,} who are "
           f"absent from the file were older on average ({lab['mean age, left out']:.1f} against "
           f"{lab['mean age, study']:.1f} years) and reported CHD slightly more often "
           f"({lab['CHD prevalence, left out']:.1%} against {lab['CHD prevalence, study']:.1%}). The sample is therefore not "
           "fully representative of the survey.")
    B.add_native_figure(doc, lambda: F.design_p1(s), "Study design.")
    P(doc, f"Cases were older than controls, with a median age of {float(age.iloc[3].split(' ')[0]):.0f} against "
           f"{float(age.iloc[2].split(' ')[0]):.0f} years. Table {st.n_tab + 1} lists the predictors with the largest "
           "standardized differences.")
    t1s = t1.reindex(t1["SMD"].abs().sort_values(ascending=False).index).head(12).copy()
    t1s["SMD"] = t1s["SMD"].round(2)
    B.add_df_table(doc, t1s, "Predictors with the largest standardized mean differences (median [IQR] or %).",
                   max_rows=12)
    B.add_df_table(doc, t("00_cleaning_log.csv"), "Cleaning steps.", max_rows=40)

    # ------------------------------------------------------------------ leakage
    B.add_heading(doc, f"Why the original {orig['Accuracy']:.0%} was inflated", 2)
    nmv = t("02_nearmiss_most_distorted.csv").set_index("Group")
    var = s["nearmiss_most_distorted"]["variable"]
    P(doc, f"NearMiss-2 applied to the full data kept controls with a median {var} of "
           f"{nmv.loc['NearMiss-2 controls', '50%']:.0f}, against {nmv.loc['All controls', '50%']:.0f} in all "
           f"controls and {nmv.loc['Cases', '50%']:.0f} in cases. A nearly uninformative enzyme therefore looked like a "
           f"strong predictor. When the same resampling was confined to the training data, AUROC fell from "
           f"{orig['AUROC']:.3f} to {nm['AUROC']:.3f}.")
    B.add_native_figure(doc, lambda: F.fig_nearmiss(s), f"{var} by group (A) and the correlations most distorted by "
                                                       "resampling (B).")
    pr = proto.reset_index().rename(columns={proto.index.name or "index": "Protocol"})
    pr.columns = ["Protocol"] + list(proto.columns)
    B.add_df_table(doc, pr, "The same random forest under four protocols.")

    # ------------------------------------------------------------------ benchmark
    B.add_heading(doc, "Leakage-free benchmark", 2)
    multi = bench.drop(index=[i for i in bench.index if i.startswith("Age only")])
    P(doc, f"Under stratified five-fold cross-validation with all preprocessing inside the folds, the multivariable "
           f"models reached AUROC {rng(multi['AUROC'], '{:.3f}')}. Logistic regression came within "
           f"{xg['AUROC'] - lr['AUROC']:.3f} of XGBoost and was better calibrated than it (slope "
           f"{lr['Calibration slope']:.3f} against {xg['Calibration slope']:.3f}, calibration-in-the-large "
           f"{lr['Calibration-in-the-large']:+.3f} against {xg['Calibration-in-the-large']:+.3f}).")
    bt = bench.reset_index().rename(columns={"index": "Model"})
    bt.columns = ["Model"] + list(bench.columns)
    B.add_df_table(doc, bt, "Out-of-fold benchmark with bootstrap 95% confidence intervals.")
    B.add_native_figure(doc, F.fig_roc_pr, "Out-of-fold ROC (A) and precision-recall (B) curves.")
    cls = uni[uni["Family"] != "Open-weight LLM"][["Model", "AUROC", "AUROC 95% CI", "Delta AUROC vs logistic",
                                                   "Delta 95% CI", "p (vs logistic)"]]
    clear = cls[cls["p (vs logistic)"] < 0.05]["Model"].tolist()
    assert clear == ["Multilayer perceptron", "Age only (logistic)"]
    P(doc, f"Table {st.n_tab + 1} compares the classical models on the fixed set of 400 test participants (100 cases) used "
           "for the LLMs. In a paired bootstrap, only the multilayer perceptron and the age-only model differed "
           "detectably from logistic regression, and both had a lower AUROC.")
    B.add_df_table(doc, cls, "Classical models on the shared 400-participant set, against logistic regression.")

    # ------------------------------------------------------------------ imbalance, calibration
    B.add_heading(doc, "Class imbalance corrections", 2)
    none = imb[imb["Strategy"] == "None"]
    P(doc, "Applied inside the training folds, weighting and random undersampling left AUROC nearly unchanged but "
           f"raised mean predicted risk from {none['Mean predicted risk'].mean():.1%} to between "
           + rng(imb.loc[imb['Strategy'].isin(['Class weighting', 'Random undersampling (1:1)']),
                         'Mean predicted risk'], '{:.0%}').replace(" to ", " and ")
           + ". NearMiss-2 reduced AUROC to "
           + rng(imb.loc[imb['Strategy'].str.startswith('NearMiss'), 'AUROC'], '{:.3f}')
           + ", close to chance, even inside the folds.")
    B.add_df_table(doc, imb.drop(columns=["Observed prevalence"]), "Imbalance strategies (out-of-fold).")
    B.add_heading(doc, "Calibration and clinical utility", 2)
    P(doc, f"Figure {st.n_fig + 1} shows reliability by decile of predicted risk and the net benefit of the leading "
           "models in decision curves.")
    B.add_native_figure(doc, F.fig_calibration_dca, "Reliability diagram (A) and decision curves (B).")

    # ------------------------------------------------------------------ temporal, subgroups
    B.add_heading(doc, "Temporal validation", 2)
    tl = temp.loc["Logistic regression (L2)"]
    P(doc, f"Trained on 1999 to 2010 ({int(tl['Train n']):,} participants) and tested on 2011 to 2016 "
           f"({int(tl['Test n']):,}), both models kept their discrimination. Calibration-in-the-large was about "
           f"{tl['Calibration-in-the-large']:.2f}, which means that both over-predict in the later cycles. An intercept "
           "update on recent data could correct this but was not tested.")
    B.add_df_table(doc, temp.reset_index(), "Temporal validation.")
    B.add_native_figure(doc, F.fig_temporal, "Prevalence by cycle (A); calibration on the later cycles (B).")
    B.add_heading(doc, "Subgroup performance", 2)
    xs = sub[sub["Model"] == "XGBoost"]
    P(doc, "Discrimination is lower inside strata that reduce the age signal (65 and over, diabetes) and rises with "
           f"income. XGBoost observed/expected ratios range from {rng(xs['O/E'])}.")
    sb = sub.copy()
    sb["AUROC (95% CI)"] = sb.apply(lambda r: f"{r['AUROC']:.3f} ({r['AUROC lo']:.3f} to {r['AUROC hi']:.3f})", axis=1)
    sb["Prevalence"] = sb["Prevalence"].map("{:.1%}".format)
    sb["O/E"] = sb["O/E"].round(2)
    B.add_df_table(doc, sb[["Model", "Grouping", "Subgroup", "n", "Cases", "Prevalence", "AUROC (95% CI)", "O/E"]],
                   "Subgroup performance.", max_rows=len(sb))

    # ------------------------------------------------------------------ associations
    B.add_heading(doc, "Associations, reverse causation and SHAP", 2)
    inv_a = a.loc[[v for v in rev if v in a.index]]
    inv_a = inv_a[(inv_a["Upper"] < 1) & (inv_a["Contrast"] == "per SD")].sort_values("OR")
    P(doc, "After age adjustment, known risk factors point the expected way, but several measures are lower in "
           "cases. The analyst labelled three of them reverse causation, because treatment after diagnosis lowers them. "
           "Per SD, the odds ratios are "
           + ", ".join(f"{r['OR']:.2f} ({r['Lower']:.2f} to {r['Upper']:.2f}) for {nice(v)}" for v, r in inv_a.iterrows())
           + ".")
    assert len(inv_a) == 3
    B.add_native_figure(doc, F.fig_associations, "Age-adjusted odds ratios (A); cholesterol (B) and pulse (C) by age "
                                                 "band.")
    sh = pd.read_csv(OUT / "figure_data" / "fig11_shap_importance.csv")
    P(doc, "After age, XGBoost relies most on " + ", ".join(nice(v) for v in sh["Feature"].iloc[1:5]) + " and "
           + nice(sh["Feature"].iloc[5]) + ". Lower cholesterol and "
           "pulse raise its predicted risk, which suggests that the model reads signs of treatment as evidence of "
           "disease. Medication use is not in the file, so this could not be tested.")
    B.add_native_figure(doc, F.fig_shap, "Mean absolute SHAP value for XGBoost on test participants.")

    # ------------------------------------------------------------------ outcome definition
    B.add_heading(doc, "Sensitivity to the outcome definition", 2)
    b, sc, mn = of["broad"], of["strict"], of["chd"]
    either, n0 = int(lab["controls with either"]), int(lab["participants"] - lab["cases"])
    orb = lambda v: "{:.2f} ({:.2f} to {:.2f})".format(*(of["assoc"].loc[(v, "per SD"), f"{c} broad"]
                                                       for c in ("OR", "Lower", "Upper")))
    assert b["xgb"]["AUROC"] < mn["xgb"]["AUROC"] < sc["xgb"]["AUROC"] and sc["fixed"] < 0.5
    assert all(of["assoc"].loc[(v, "per SD"), "OR broad"] > of["assoc"].loc[(v, "per SD"), "OR chd"]
               for v in ("Total-Cholesterol", "Systolic", "X60-sec-pulse"))
    P(doc, f"NHANES asks about heart attack and angina separately from CHD, and {either:,} of the {n0:,} participants without "
           f"reported CHD ({either / n0:.1%}) reported one or both ({int(lab['controls with heart attack']):,} heart attack, "
           f"{int(lab['controls with angina']):,} angina). We therefore repeated the leakage audit, benchmark, association "
           "analysis and temporal validation with two other definitions. The broader one also counts heart attack or "
           "angina as a case. The stricter one keeps the original cases and removes the controls who reported either "
           "condition.")
    P(doc, f"The main findings held under both definitions (Table {st.n_tab + 1}). With the broader outcome "
           f"({b['cases']:,} cases), AUROC was {b['xgb']['AUROC']:.3f} for XGBoost and {b['lr']['AUROC']:.3f} for logistic "
           f"regression, slightly lower than in the main analysis. With the stricter controls it rose to "
           f"{sc['xgb']['AUROC']:.3f} and {sc['lr']['AUROC']:.3f}. Resampling before the split inflated performance in every "
           f"case. Once NearMiss-2 was confined to the training data, AUROC fell from {b['leaky']:.3f} to {b['fixed']:.3f} with "
           f"the broader outcome and from {sc['leaky']:.3f} to {sc['fixed']:.3f}, below chance, with the stricter controls.")
    P(doc, f"The inverse associations also remained with the broader outcome, although they were weaker. Per SD, the odds "
           f"ratios were {orb('Total-Cholesterol')} for total cholesterol, {orb('X60-sec-pulse')} for resting pulse and "
           f"{orb('Systolic')} for systolic pressure.")
    B.add_df_table(doc, B.outcome_table(of), "Main results under three outcome definitions. The two resampling columns refer "
                                            "to the random forest of the leakage audit and do not depend on the model named "
                                            "in the row.")
    B.add_heading(doc, "Sensitivity to the survey weights", 2)
    wa, wp = wf["assoc"], wf["prev"]
    P(doc, f"The main analysis treats the participants as a simple sample. Repeated with the NHANES examination weights, "
           f"strata and sampling units (Implementation/diag_survey_weights.py), the estimated CHD prevalence was "
           f"{wp.loc['weighted', 'Prevalence']:.2%} against {wp.loc['unweighted', 'Prevalence']:.2%} unweighted. Discrimination "
           f"rose slightly (XGBoost {wl[0]['AUROC']:.3f}, logistic regression {wl[1]['AUROC']:.3f}) and the ranking of the "
           f"models did not change. Calibration did change. XGBoost had the slope closer to 1 ({wl[0]['Calibration slope']:.3f} "
           f"against {wl[1]['Calibration slope']:.3f}), while logistic regression kept the calibration-in-the-large closer to 0 "
           f"({wl[1]['Calibration-in-the-large']:+.3f} against {wl[0]['Calibration-in-the-large']:+.3f}). Logistic regression is "
           f"therefore better calibrated only in the unweighted analysis. The inverse associations remained (total "
           f"cholesterol OR {wa.loc['Total-Cholesterol', 'OR weighted']:.2f} per SD, pulse {wa.loc['X60-sec-pulse', 'OR weighted']:.2f}, "
           f"systolic {wa.loc['Systolic', 'OR weighted']:.2f}). The study file holds only part of each cycle's adults, so these are "
           "not national estimates.")
    B.add_df_table(doc, B.weights_table(wf), "Out-of-fold discrimination and calibration without and with the survey weights "
                                             "(weighted intervals: 500 bootstrap draws of sampling units within strata).")

    # ------------------------------------------------------------------ sample size and LLM A
    B.add_heading(doc, "LLM Experiment A: prediction and sample efficiency", 2)
    P(doc, f"The best LLM ({best_llm['Model'].replace(' | yes_no | ', ', P(Yes), ').replace(' | verbalized | ', ', stated, ')}) reaches AUROC {best_llm['AUROC']:.3f}, close to logistic regression "
           f"trained on 100 labelled participants ({lr100:.3f}) and {lr_u - best_llm['AUROC']:.3f} below logistic "
           f"regression trained on the full training split. Stacking the best LLM with XGBoost gave "
           f"{stack.iloc[2]:.3f} against {stack.iloc[0]:.3f} for XGBoost alone.")
    mt = pd.DataFrame([{"Model": m["name"], "Parameters (B)": m["params_b"], "Checkpoint": m["hf_id"],
                        "Revision": m["revision_sha"][:7], "Precision": m["precision_used"]}
                       for m in manifest["models"]])
    shots = [str(k) for k in manifest["few_shot_k"]]
    P(doc, f"Table {st.n_tab + 1} lists the four open-weight models. They ran locally with Hugging Face transformers on one "
           f"GPU, with greedy decoding, {', '.join(shots[:-1])} or {shots[-1]} in-context examples (shots), and a response "
           "cache.")
    B.add_df_table(doc, mt, "Language models.")
    B.add_native_figure(doc, lambda: F.design_p2(models, eff, topk), "The four LLM experiments and their classical "
                                                                    "references.")
    B.add_native_figure(doc, lambda: F.fig_sample_efficiency(eff, pred),
                        "AUROC by number of labelled examples: classical learning curves and every LLM configuration.")
    pt = B.prediction_table(pred)
    B.add_df_table(doc, pt, "Every LLM configuration on the 400-participant set. " + B.PRED_NOTE)
    B.add_native_figure(doc, F.fig_unified, "Every model on the same 400 participants (A) and ROC of the best model "
                                            "per family (B).")

    B.add_heading(doc, f"Few-shot loss of the {inv_model} signal", 3)
    P(doc, f"With one fixed example set, {inv_model}'s P(Yes) AUROC fell from {inv.loc[0]:.3f} at 0 shots to "
           f"{inv.loc[shots_max]:.3f} at {shots_max} shots, and its score turned against age. Two GPU diagnostics "
           "followed. In the first, the model kept a large share of next-token probability on Yes and No (median "
           f"{rng(m_inv['mass median'])} against {rng(m_oth['mass median'])} for the comparison model), so the "
           "result is unlikely to be a scoring artifact. In the second, each participant received a different example set, "
           f"and AUROC was {rng(rs_inv['AUROC (per-participant sets)'], '{:.3f}')} (age correlation about "
           f"{rs_inv['rho age (per-participant sets)'].mean():+.2f}). The examples therefore erase the signal, and the "
           f"fixed set pushed it below chance. The other models moved by at most {shift:.3f} AUROC.")
    rst = rs[["Model", "Shots", "AUROC (fixed set)", "AUROC (per-participant sets)", "95% CI", "rho age (fixed set)",
              "rho age (per-participant sets)"]]
    B.add_df_table(doc, rst, "Fixed versus per-participant example sets.", max_rows=len(rst))
    ms = mass[["Model", "Shots", "prompt tokens", "mass median", "share mass < 0.5", "most common top1",
               "AUROC (ratio)", "rho ratio~Age"]]
    B.add_df_table(doc, ms, "Probability mass on Yes plus No (50 participants).", max_rows=len(ms))
    B.add_df_table(doc, drv, "Score drivers: Spearman correlation of each score with the label and key predictors.",
                   max_rows=len(drv))

    # ------------------------------------------------------------------ LLM B
    B.add_heading(doc, "LLM Experiment B: variable selection", 2)
    P(doc, "Ranking variables from their names and units alone, the language models came close to data-driven "
           f"selection. With 10 variables, logistic regression reached {rng(lr_tk.loc[llm_rows, '10'], '{:.3f}')} "
           f"on the LLM rankings, against {lr_tk.loc['LASSO', '10']:.3f} for LASSO and "
           f"{lr_tk.loc['Random (mean of 5)', '10']:.3f} for random orderings.")
    B.add_native_figure(doc, lambda: F.fig_topk(topk), "Test AUROC by number of selected variables.")
    tkt = topk.copy()
    B.add_df_table(doc, tkt, "Top-k AUROC by ranking.", max_rows=len(tkt))
    bz = biased.reset_index().rename(columns={"index": "Variable"})
    bz.columns = ["Variable"] + list(biased.columns)
    P(doc, f"Table {st.n_tab + 1} gives the rank (out of 48) of variables whose importance comes from bias, treatment or "
           "the old resampling artifact.")
    B.add_df_table(doc, bz, "Ranks of known trap variables.")
    B.add_table_figure(doc, lambda d: B.shaded_matrix(d, F.rank_agreement(rank_all), -1, 1),
                       "Spearman agreement between rankings.")
    B.add_heading(doc, "Variable selection with few labelled rows", 3)
    P(doc, B.small_sample_text(ss))
    hy = ss["hybrid"].loc[50:500]
    P(doc, f"A LASSO on all 48 variables that uses the LLM ranking as a prior beat plain LASSO by "
           f"{rng(hy['mean'], '{:.3f}')} at 50 to 500 rows, but the ranges across samples include zero.")
    sst = s10.join(ss["full48"].rename(columns=lambda c: f"{c}, all 48"))
    sst.insert(0, "Training rows", [f"{n:,}" + (" (full)" if n == ss["n_full"] else "") for n in sst.index])
    B.add_df_table(doc, sst, f"Mean test AUROC by training rows: top-10 rankings, age only, and models on all 48 "
                             f"variables ({ss['draws']} samples per size; one fit for the full split).")
    B.add_native_figure(doc, lambda: F.fig_small_sample(ss), "Test AUROC by training rows for top-10 rankings (A) and "
                                                             "models on all 48 variables (B). Dashed line: age alone.")

    # ------------------------------------------------------------------ LLM C
    B.add_heading(doc, "LLM Experiment C: causal critique", 2)
    P(doc, f"With the original prompt, no model separated the five categories (Cohen's kappa {rng(crit[KAPPA])}). "
           f"Of the {n_rev} reverse-causation items, the number correctly flagged was "
           + ", ".join(f"{k} for {m}" for m, k in rc_hits.items()) + ".")
    ct = crit.reset_index().rename(columns={"index": "Model"})
    ct.columns = ["Model"] + list(crit.columns)
    B.add_df_table(doc, ct, "Agreement with the reference labels.")
    cr = critic.copy()
    for c in cr.columns[2:]:
        cr[c] = cr[c].astype(str).str.replace("_", " ")
    B.add_df_table(doc, cr, "Reference and LLM labels for every association.", max_rows=len(cr))

    B.add_heading(doc, "Structured prompt", 3)
    P(doc, B.critic_text(cs))
    sm = cs["summary"]
    cst = pd.DataFrame([{
        "Model": m, "Kappa, original": f"{sm.loc[(m, 'original'), 'Kappa']:.2f}",
        "Kappa, definitions only": f"{sm.loc[(m, 'definitions'), 'Kappa']:.2f}",
        "Kappa, structured": f"{cs['main'][m]:.2f}",
        "Change (95% CI)": f"{r['Change']:+.2f} ({r['Change lo']:+.2f} to {r['Change hi']:+.2f})",
        "Range over category orders": f"{cs['range'][m][0]:.2f} to {cs['range'][m][1]:.2f}",
        "Orders meeting the criterion": f"{len(cs['better'][m])} of {len(cs['orders'])}"}
        for m in cs["models"] for r in [sm.loc[(m, "structured")]]])
    B.add_df_table(doc, cst, "Causal critique by prompt. Original is a rerun, which can differ from the saved labels by "
                             "one item per model.")
    B.add_native_figure(doc, lambda: F.fig_critic_prompts(cs), "Cohen's kappa by prompt, with 95% bootstrap intervals.")

    # ------------------------------------------------------------------ LLM D
    B.add_heading(doc, "LLM Experiment D: explanation faithfulness", 2)
    P(doc, f"Given the model's SHAP values, the LLMs wrote mostly faithful explanations (top-5 precision "
           f"{rng(g['Claim precision (top 5)'])}, direction accuracy {rng(g['Direction accuracy'])}). Without them, "
           f"precision fell to {rng(ug['Claim precision (top 5)'])} and unsupported claims rose to "
           f"{rng(ug['Unsupported claims'])}. Top-3 recall was {rng(g['Top-3 recall'])} with SHAP values and "
           f"{rng(ug['Top-3 recall'])} without.")
    ex = B.extractor_facts(DIAG, faith)
    P(doc, B.extractor_text(ex))
    B.add_df_table(doc, ex["table"], "Explanation faithfulness under two claim extractors.", max_rows=len(ex["table"]))
    B.add_native_figure(doc, lambda: F.fig_faithfulness(faith), "Faithfulness of grounded and ungrounded "
                                                                "explanations.")
    B.add_df_table(doc, faith, "Explanation faithfulness.", max_rows=len(faith))

    # ------------------------------------------------------------------ export
    B.add_heading(doc, "Saved models and portable export for hardware", 2)
    P(doc, "Every classical model and both stacked ensembles are saved as complete pipelines with model cards in "
           "outputs_v7/models, and each reloads and reproduces its predictions exactly. The LLMs are not trained "
           "here, so llm_manifest.json records their checkpoints, revisions, precision and prompts. The linear "
           "models are also exported as constants (JSON and a C header). Predictions recomputed from the constants alone "
           f"match the pipeline, and single precision costs no discrimination (Table {st.n_tab + 1}).")
    pe = port.copy()
    for c in [c for c in pe.columns if c.startswith("Max")]:
        pe[c] = pe[c].map("{:.1e}".format)
    B.add_df_table(doc, pe, "Portable export check.")
    P(doc, "The hardware implementation and its measurements are future work.")

    # ------------------------------------------------------------------ status
    B.add_heading(doc, "Run status, open items and next steps", 2)
    P(doc, "The v7 pipeline ran as a Slurm job on HiPerGator (Implementation/submit_chd_v7.slurm), which also rebuilds the "
           "two manuscripts in Manuscripts/v7. All four LLMs completed every experiment, including the 32-shot prompts "
           "that ran out of memory in v6. The outcome-definition analysis ran as a separate job "
           "(Implementation/submit_diag_broader_outcome.slurm), and its first run, with the original outcome, reproduced "
           "the published tables. The survey-weights analysis ran as a CPU job (Implementation/submit_diag_survey_weights.slurm, "
           "about 5 minutes) and reproduces the unweighted benchmark exactly.")
    status = pd.DataFrame([
        ["Hardware measurements", "Pending", "Future work", "Authors to add"],
        *([["Second rating of the causal labels", "Pending", "Labels come from one analyst",
            "A clinician completes the blinded form"]] if cs["rater2"] is None else []),
    ], columns=["Item", "Status", "Cause", "Next step"])
    B.add_df_table(doc, status, "Open items.")
    P(doc, f"The outputs behind this report are in Outputs-Tables-Figures-Models/outputs_v7. They comprise "
           f"{len(list(TAB.glob('*.csv')))} tables, {len(list((OUT / 'figure_data').glob('*.csv')))} figure-data "
           f"files, {len(list(DIAG.glob('*.csv')))} diagnostic files, a folder for the outcome-definition analysis "
           "(diagnostics/broader_outcome), one for the survey-weights analysis (diagnostics/survey_weights), saved models and portable exports, and the LLM response cache.")

    # ------------------------------------------------------------------ save (no front section for the report)
    marker = next(p for p in doc.paragraphs if p.text == B.FRONT_MARKER)
    marker._p.getparent().remove(marker._p)
    B.save_both(doc, st.charts, DOCX)
    print(DOCX)


if __name__ == "__main__":
    main()
