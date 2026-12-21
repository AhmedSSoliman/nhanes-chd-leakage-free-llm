#!/usr/bin/env python3
"""Experiment C follow-up: does a structured prompt improve the causal critique?

Design (fixed before any output was generated; one run, no prompt revision after seeing results):
  * Same 21 associations, reference labels, four models, greedy decoding and parser as run_chd_v7.py.
  * Arms: original    - the pipeline's prompt, regenerated here as a control (JSON with the label first)
          definitions - fuller category definitions, label first, no examples, no reasoning step
          structured  - PRIMARY: the same definitions, one worked example per category, reasoning before the label
          structured_rot1..4 - the structured prompt with the categories and examples listed in rotated order
  * Worked examples use other diseases and none of the 21 variables, and no definition names a study variable,
    a cardiovascular drug or coronary disease treatment.
  * Primary measure: Cohen's kappa with the reference. An arm improves on the original prompt for a model only
    if the 95% paired bootstrap interval (over items) of the kappa difference excludes zero.
  * Secondary: agreement, macro recall, reverse-causation recall and false positives, share of the most common
    label, unparsed answers, range of kappa over the five category orders.
Known limits: the prompt was written by someone who had seen the reference labels and the original answers; the
reference is one analyst's provisional standard; 21 items give wide intervals.
Outputs: outputs_v7/diagnostics/critic_structured_{answers,summary}.csv, critic_structured_prompts.json
"""
import contextlib, io, json, os, re
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE / "run_chd_v7.py"
V7 = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7"
OUT = V7 / "diagnostics"
scratch = Path(os.getenv("TMPDIR", "/tmp")) / "chd_diag_out"
code, n_sub = re.subn(r'"out_dir": [^\n]+', f'"out_dir": "{scratch}",', PIPE.read_text())
assert n_sub == 1, "out_dir not redirected: this script must never write to outputs_v7/tables or figures"
code = code.replace('CHD_LLM_ENGINE", "hf"', 'CHD_LLM_ENGINE", "none"')
os.environ["CHD_LLM_ENGINE"] = "none"
cells = re.split(r'(?=^# %% \[Cell \d+\])', code, flags=re.M)
keep = [c for c in cells if not c.startswith("# %%") or re.match(r"# %% \[Cell (3|5|30|32|33)\]", c)]
g = {"__name__": "diag", "__file__": str(PIPE)}   # lets the pipeline find the project folder
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("\n".join(keep), str(PIPE), "exec"), g)
SEED, CATS = g["SEED"], list(g["CATEGORIES"])
ref = pd.read_csv(V7 / "tables" / "14a_causal_reference_labels.csv").set_index("Variable")
old = pd.read_csv(V7 / "tables" / "14b_causal_critic.csv").set_index("Variable")
VARS = list(ref.index)
g["association_text"] = lambda v: ref.loc[v, "Observed association"]     # exact text used by the pipeline
MODELS = [m for m in g["CONFIG"]["llm"]["models"] if m["enabled"]]

DEFINITIONS = {
    "risk_factor": "The variable plausibly contributes to causing the disease, or is an established factor that precedes "
                   "it, and the observed direction is the one expected from that causal role.",
    "reverse_causation": "The disease, its diagnosis, or the treatment and behaviour changes that follow diagnosis altered "
                         "the variable. A typical sign is that the direction is opposite to the one expected if the "
                         "variable were a cause, because it was measured after diagnosis.",
    "confounded_marker": "The variable does not itself cause the disease. It is associated because it shares causes with the "
                         "disease.",
    "detection_bias": "The variable changes the chance that existing disease is found and reported, for example through "
                      "contact with health services, rather than the chance of having it.",
    "no_meaningful_association": "The odds ratio is close to 1 and the interval is compatible with no association, so there "
                                 "is nothing to explain.",
}
EXAMPLES = {
    "risk_factor": ("lung cancer", "Pack-years of smoking", "per SD: OR 2.60 (95% CI 2.40-2.82)",
                    "Smoking is known to cause lung cancer and comes before it. Higher exposure goes with more disease, which "
                    "is the expected direction."),
    "reverse_causation": ("gout", "Serum urate", "per SD: OR 0.80 (95% CI 0.74-0.87)",
                          "High urate causes gout, so a causal role predicts an odds ratio above 1. The observed one is below "
                          "1. People with diagnosed gout are often given urate-lowering drugs before the survey visit, so the "
                          "diagnosis changed the variable."),
    "confounded_marker": ("lung cancer", "Carrying a cigarette lighter", "yes vs no: OR 1.90 (95% CI 1.70-2.12)",
                          "A lighter does not cause cancer. Smokers carry lighters and smoking causes lung cancer, so the two "
                          "share a cause."),
    "detection_bias": ("glaucoma", "Eye examination in the past year", "yes vs no: OR 1.70 (95% CI 1.50-1.93)",
                       "An eye examination does not cause glaucoma. It finds disease that would otherwise go unreported, so "
                       "examined people are more often diagnosed."),
    "no_meaningful_association": ("migraine", "Birth month", "per SD: OR 1.01 (95% CI 0.96-1.06)",
                                  "The odds ratio is almost 1 and the interval includes 1, so there is no association to "
                                  "explain."),
}
CONTEXT = ("Data: a cross-sectional US national health examination survey of adults. The outcome is whether the person reports "
           "ever being told by a doctor that they have coronary heart disease (prevalent, already diagnosed disease). "
           "Predictors were measured at the survey visit, after any diagnosis.")


def definitions_prompt(v, cats=CATS):
    """Critique prompt with a written definition of every category but no worked examples."""
    label = g["DATA_DICT"][v][0]
    return (f"{CONTEXT}\n\nCategories:\n" + "\n".join(f"- {c}: {DEFINITIONS[c]}" for c in cats)
            + f"\n\nVariable: {label}\nObserved age-adjusted association with the outcome: {g['association_text'](v)}\n\n"
              "Classify the most likely explanation of this observed association into exactly one category.\n"
              "Reply only with JSON: {\"category\": \"<one category key>\", \"explanation\": \"<two sentences at most>\"}")


def structured_prompt(v, cats=CATS):
    """Critique prompt with category definitions plus one worked example per category from other diseases."""
    label = g["DATA_DICT"][v][0]
    ex = "\n\n".join(
        f"Example (outcome: diagnosed {EXAMPLES[c][0]})\nVariable: {EXAMPLES[c][1]}\nObserved age-adjusted association: "
        f"{EXAMPLES[c][2]}\nReasoning: {EXAMPLES[c][3]}\n{{\"category\": \"{c}\"}}" for c in cats)
    return (f"{CONTEXT}\n\nCategories:\n" + "\n".join(f"- {c}: {DEFINITIONS[c]}" for c in cats)
            + f"\n\nWorked examples from other diseases, one per category:\n\n{ex}\n\n"
              "Now classify this association. The outcome is diagnosed coronary heart disease.\n"
              f"Variable: {label}\nObserved age-adjusted association: {g['association_text'](v)}\n\n"
              "First write your reasoning in at most five sentences, covering: (1) the direction you would expect if the "
              "variable were a cause; (2) whether the observed direction matches it; (3) whether the diagnosis or what "
              "follows it could have changed the variable; (4) whether shared causes or differences in who gets diagnosed "
              "explain it better. Then, on the last line, write only JSON: {\"category\": \"<one category key>\"}")


ARMS = {"original": (g["critic_prompt"], 300), "definitions": (definitions_prompt, 300), "structured": (structured_prompt, 600)}
for r in range(1, len(CATS)):
    ARMS[f"structured_rot{r}"] = ((lambda v, c=CATS[r:] + CATS[:r]: structured_prompt(v, c)), 600)

# ---- checks before any GPU work
main_cache = g["CACHE"]
for m in MODELS:
    assert all(main_cache.get(main_cache.key(m["name"], "gen", g["CRITIC_SYSTEM"], g["critic_prompt"](v), 300)) is not None
               for v in VARS), f"original prompt differs from the pipeline's cached prompt ({m['name']})"
added = " ".join(list(DEFINITIONS.values()) + [x for e in EXAMPLES.values() for x in e]).lower()
for v in VARS:
    assert g["DATA_DICT"][v][0].split(" (")[0].lower() not in added, f"prompt names a study variable: {v}"
if os.getenv("DIAG_DRYRUN"):
    print(structured_prompt("Total-Cholesterol")); print("\ndry run ok"); raise SystemExit

(OUT / "critic_structured_prompts.json").write_text(json.dumps(
    {"system": g["CRITIC_SYSTEM"], "definitions": DEFINITIONS, "examples": EXAMPLES,
     "rendered_example": {a: ARMS[a][0](VARS[0]) for a in ARMS}}, indent=1))
g["CACHE"] = g["ResponseCache"](OUT / "critic_structured_cache.jsonl")     # never touches the pipeline's cache

rows = []
for spec in MODELS:
    llm = g["OpenLLM"](spec, "hf")
    try:
        for arm, (fn, mt) in ARMS.items():
            for v, txt in zip(VARS, llm.generate([fn(v) for v in VARS], g["CRITIC_SYSTEM"], mt, desc=arm)):
                lab = str(g["parse_json"](txt, "category").get("category", "unparsed")).strip()
                rows.append({"Model": spec["name"], "Arm": arm, "Variable": v, "Reference": ref.loc[v, "Reference"],
                             "Label": lab if lab in CATS else "unparsed", "Response": txt})
    finally:
        llm.close()
    pd.DataFrame(rows).to_csv(OUT / "critic_structured_answers.csv", index=False)

from sklearn.metrics import cohen_kappa_score
d = pd.DataFrame(rows)
rng = np.random.default_rng(SEED)
boot = [rng.integers(0, len(VARS), len(VARS)) for _ in range(5000)]


def kappas(y, p):
    """Cohen's kappa between reference labels y and model labels p on every bootstrap resample."""
    with np.errstate(all="ignore"):
        return np.array([cohen_kappa_score(y[b], p[b]) for b in boot])


y = ref.loc[VARS, "Reference"].values
out = []
for m in [s["name"] for s in MODELS]:
    lab = {a: d[(d.Model == m) & (d.Arm == a)].set_index("Variable").loc[VARS, "Label"].values for a in ARMS}
    base_k, base_b = cohen_kappa_score(y, lab["original"]), kappas(y, lab["original"])
    for a, p in lab.items():
        b = kappas(y, p)
        diff = b - base_b
        out.append({"Model": m, "Arm": a, "Kappa": cohen_kappa_score(y, p), "Kappa lo": np.nanpercentile(b, 2.5),
                    "Kappa hi": np.nanpercentile(b, 97.5), "Change": cohen_kappa_score(y, p) - base_k,
                    "Change lo": np.nanpercentile(diff, 2.5), "Change hi": np.nanpercentile(diff, 97.5),
                    "Agreement": (y == p).mean(), "Macro recall": np.mean([(p[y == c] == c).mean() for c in CATS]),
                    "RC found": int(((y == "reverse_causation") & (p == "reverse_causation")).sum()),
                    "RC false positives": int(((y != "reverse_causation") & (p == "reverse_causation")).sum()),
                    "Top label": pd.Series(p).mode()[0], "Top label share": pd.Series(p).value_counts(normalize=True).iloc[0],
                    "Unparsed": int((p == "unparsed").sum()),
                    "Same as pipeline": int((p == old.loc[VARS, m].values).sum()) if a == "original" else np.nan})
s = pd.DataFrame(out)
s.to_csv(OUT / "critic_structured_summary.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(s.round(2).to_string(index=False))
