#!/usr/bin/env python3
"""Experiment D follow-up: do the explanation-faithfulness results depend on the model that extracts the claims?

The pipeline uses one extractor, Phi-4-mini-instruct, which is also one of the four models being scored. This script
repeats the extraction with a second model that is not scored in the study, Llama-3.1-8B-Instruct.

Design (fixed before any output of the second extractor was generated; one run, no prompt revision afterwards):
  * Same 320 saved explanations (4 models x grounded/ungrounded x 40 participants), read from the pipeline's response
    cache. No explanation is regenerated. Same extraction prompt, greedy decoding, token limit, parser and scoring.
  * Control 1: re-scoring the cached Phi-4-mini claims must reproduce table 15a, or the script stops.
  * Control 2: both extractors read the 40 template explanations, whose claims are known, which gives the accuracy
    of each extractor itself (precision and recall of variable-direction pairs).
  * Primary question: is claim precision (top 5) higher for grounded than ungrounded explanations under the second
    extractor, for each model? Paired by participant, 95% bootstrap interval (5,000 resamples of participants).
  * Secondary: every faithfulness metric under both extractors, their difference with intervals, overlap of the
    extracted claims, and whether Phi-4-mini scores its own explanations more favourably than the second extractor does
    (difference between extractors for Phi-4-mini's explanations minus the mean difference for the other three models).
Known limits: Llama-3.1-8B is from the same family as one scored model (Llama-3.2-3B); both extractors are language
models, so agreement between them is not proof that the claims are right; 40 participants per cell.

Outputs in outputs_v7/diagnostics/: second_extractor_{claims,summary,grounding,agreement,control}.csv
Run:  python diag_second_extractor.py --check      controls that need no GPU
      sbatch submit_diag_second_extractor.slurm    the full run
"""
import ast, contextlib, io, json, os, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE / "run_chd_v7.py"
V7 = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7"
OUT = V7 / "diagnostics"
CHECK = "--check" in sys.argv
FIRST = "Phi-4-mini-instruct"
SECOND = {"name": "Llama-3.1-8B-Instruct", "hf_id": "meta-llama/Llama-3.1-8B-Instruct", "params_b": 8.0,
          "quant": "full", "chat_kwargs": {}}

# ---------- load only the parts of the pipeline that are needed ----------
scratch = Path(os.getenv("TMPDIR", "/tmp")) / "chd_diag_out"
code, n_sub = re.subn(r'"out_dir": [^\n]+', f'"out_dir": "{scratch}",', PIPE.read_text())
assert n_sub == 1, "out_dir not redirected: this script must never write to outputs_v7/tables or figures"
code = code.replace('CHD_LLM_ENGINE", "hf"', 'CHD_LLM_ENGINE", "none"')
os.environ["CHD_LLM_ENGINE"] = "none"
cells = {int(m.group(1)): c for c in re.split(r'(?=^# %% \[Cell \d+\])', code, flags=re.M)
         if (m := re.match(r"# %% \[Cell (\d+)\]", c))}


def functions(n, names) -> str:
    """Source of the named functions in Cell n, without running the rest of that cell."""
    return "\n\n".join(ast.get_source_segment(cells[n], x) for x in ast.parse(cells[n]).body
                       if isinstance(x, ast.FunctionDef) and x.name in names)


# Cell 41 fits the explained model and defines the prompts and scoring; its two SHAP figures are not needed here.
cell41, n_sub = re.subn(r"shap_sample = .*?save_fig\(fig, \"fig12_shap_dependence\"\)", "", cells[41], flags=re.S)
assert n_sub == 1
parts = [cells[3], cells[5], functions(14, {"make_preprocessor", "make_gbm"}), cells[30], cells[32], cells[33],
         functions(37, {"var_of"}), cell41]
g = {"__name__": "diag", "__file__": str(PIPE)}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("\n\n".join(parts), str(PIPE), "exec"), g)
SEED, ids, score = g["SEED"], list(g["exp_ids"]), g["score_claims"]
MODELS = [m["name"] for m in g["MODEL_SPECS"]]
CONDS = ["grounded", "ungrounded"]
METRICS = ["Claims per explanation", "Claim precision (top 5)", "Top-3 recall", "Direction accuracy", "Unsupported claims"]

# ---------- saved explanations and first-extractor claims (pipeline cache, read only) ----------
cache = g["ResponseCache"](V7 / "llm_cache.jsonl")
g["CACHE"] = g["ResponseCache"](OUT / "second_extractor_cache.jsonl")     # new answers never touch the pipeline's cache


def saved(model, system, prompt, tokens) -> str:
    """One answer from the pipeline's cache; stops if it is missing, so nothing is silently regenerated."""
    t = cache.get(cache.key(model, "gen", system, prompt, tokens))
    assert t is not None, f"no cached answer for {model}"
    return g["strip_thinking"](t)


def claims_of(answer):
    """Claims in an extractor's answer, and whether any claim could be read."""
    cl = g["parse_claims"](answer)
    return cl, bool(cl)


def pairs(claims) -> set:
    """Valid (variable, direction) pairs."""
    return {(c["variable"], c["direction"]) for c in claims if isinstance(c, dict)
            and c.get("variable") in g["ALL_FEATURES"] and c.get("direction") in ("increases", "decreases")}


NARR = {(m, c, p): saved(m, g["EXPLAIN_SYSTEM"], g["explain_prompt"](p, c == "grounded"), 350)
        for m in MODELS for c in CONDS for p in ids}
RAW = {FIRST: {k: saved(FIRST, g["EXTRACT_SYSTEM"], g["extract_prompt"](t), 400) for k, t in NARR.items()}}


def score_rows(extractor) -> list:
    """Faithfulness scores of every explanation from one extractor's answers."""
    rows = []
    for (m, c, p), ans in RAW[extractor].items():
        cl, ok = claims_of(ans)
        rows.append({"Extractor": extractor, "Generator": m, "Condition": c, "pid": p, "Parsed": ok,
                     **score(p, cl), "Claims": json.dumps(cl), "Answer": ans, "Explanation": NARR[(m, c, p)]})
    return rows


# Control 1: the saved explanations and claims must give back the published table. Until the pipeline is rerun with
# parse_claims, table 15a still holds the values of the earlier parser, which dropped every answer without a "claims" key.
d = pd.DataFrame(score_rows(FIRST))
pub = pd.read_csv(V7 / "tables" / "15a_explanation_faithfulness.csv").set_index(["Generator", "Condition"])
old = pd.DataFrame([{"Generator": m, "Condition": c, "Read": "claims" in g["parse_json"](a, "claims"),
                     **score(p, g["parse_json"](a, "claims").get("claims", []))} for (m, c, p), a in RAW[FIRST].items()])
gap = {}
for name, x in (("current parser", d), ("earlier parser", old)):
    got = x.groupby(["Generator", "Condition"])[METRICS].mean()
    gap[name] = (got - pub.loc[got.index, METRICS]).abs().max().max()
print("Control 1: largest difference from table 15a:", {k: float(f"{v:.1e}") for k, v in gap.items()})
print(f"Answers the earlier parser could not read: {(~old['Read']).sum()} of {len(old)}; now without a claim: {(~d['Parsed']).sum()}")
assert min(gap.values()) < 1e-3, "table 15a is not reproduced by either parser"
if gap["current parser"] >= 1e-3:
    print("NOTE: table 15a is stale; rerun the pipeline before building the papers.")
if CHECK:
    sys.exit(0)

# ---------- second extractor, and both extractors on the template explanations ----------
template = {p: g["template_explanation"](p) for p in ids}
TEMPL = {}
for spec in (SECOND, next(m for m in g["MODEL_SPECS"] if m["name"] == FIRST)):
    llm = g["OpenLLM"](spec, "hf")
    try:
        TEMPL[spec["name"]] = llm.generate([g["extract_prompt"](template[p][0]) for p in ids], g["EXTRACT_SYSTEM"], 400,
                                           desc="template control")
        if spec is SECOND:
            keys = list(NARR)
            RAW[spec["name"]] = dict(zip(keys, llm.generate([g["extract_prompt"](NARR[k]) for k in keys],
                                                            g["EXTRACT_SYSTEM"], 400, desc="claims")))
    finally:
        llm.close()
S2 = SECOND["name"]
d = pd.concat([d, pd.DataFrame(score_rows(S2))], ignore_index=True)
d.to_csv(OUT / "second_extractor_claims.csv", index=False)

# Control 2: accuracy of each extractor where the right answer is known.
rows = []
for ext, answers in TEMPL.items():
    tp = n_got = n_true = exact = 0
    for p, a in zip(ids, answers):
        got_p, true_p = pairs(claims_of(a)[0]), pairs(template[p][1])
        tp += len(got_p & true_p); n_got += len(got_p); n_true += len(true_p); exact += got_p == true_p
    rows.append({"Extractor": ext, "Explanations": len(ids), "Known claims": n_true, "Extracted claims": n_got,
                 "Precision": tp / max(n_got, 1), "Recall": tp / n_true, "Exact match": exact / len(ids)})
pd.DataFrame(rows).to_csv(OUT / "second_extractor_control.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------- intervals: participants are resampled, the same resamples for every comparison ----------
rng = np.random.default_rng(SEED)
BOOT = rng.integers(0, len(ids), (5000, len(ids)))
W = {k: x.set_index("pid").loc[ids, METRICS] for k, x in d.groupby(["Extractor", "Generator", "Condition"])}


def boot_mean(x) -> np.ndarray:
    """Mean over participants in every resample (explanations without a valid claim are missing for some metrics)."""
    with np.errstate(all="ignore"):
        return np.nanmean(np.asarray(x, float)[BOOT], axis=1)


def ci(b) -> tuple:
    """95% percentile interval."""
    return np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)


summ, ground, agree = [], [], []
for m in MODELS:
    for c in CONDS:
        for k in METRICS:
            a, b = W[(FIRST, m, c)][k], W[(S2, m, c)][k]
            lo, hi = ci(boot_mean(b) - boot_mean(a))
            summ.append({"Generator": m, "Condition": c, "Metric": k, FIRST: a.mean(), S2: b.mean(),
                         "Difference": b.mean() - a.mean(), "Diff lo": lo, "Diff hi": hi})
        j, same, shared = [], 0, 0
        for p in ids:
            x, z = (pairs(claims_of(RAW[e][(m, c, p)])[0]) for e in (FIRST, S2))
            vx, vz = {v for v, _ in x}, {v for v, _ in z}
            j.append(len(vx & vz) / len(vx | vz) if vx | vz else 1.0)
            shared += len(vx & vz); same += len({v for v, _ in x & z})
        agree.append({"Generator": m, "Condition": c, "Variable overlap (Jaccard)": np.mean(j),
                      "Shared variables": shared, "Same direction": same / max(shared, 1),
                      f"Parsed, {FIRST}": d[(d.Extractor == FIRST) & (d.Generator == m) & (d.Condition == c)]["Parsed"].mean(),
                      f"Parsed, {S2}": d[(d.Extractor == S2) & (d.Generator == m) & (d.Condition == c)]["Parsed"].mean()})
    for e in (FIRST, S2):
        for k in METRICS:
            x, z = W[(e, m, "grounded")][k], W[(e, m, "ungrounded")][k]
            lo, hi = ci(boot_mean(x) - boot_mean(z))
            ground.append({"Extractor": e, "Generator": m, "Metric": k, "Grounded": x.mean(), "Ungrounded": z.mean(),
                           "Difference": x.mean() - z.mean(), "Diff lo": lo, "Diff hi": hi})
# Self-scoring: (first - second extractor) for Phi-4-mini's own explanations minus the mean of the other models.
for c in CONDS:
    for k in METRICS:
        f = lambda m: boot_mean(W[(FIRST, m, c)][k]) - boot_mean(W[(S2, m, c)][k])
        pt = lambda m: W[(FIRST, m, c)][k].mean() - W[(S2, m, c)][k].mean()
        oth = [m for m in MODELS if m != FIRST]
        lo, hi = ci(f(FIRST) - np.mean([f(m) for m in oth], axis=0))
        summ.append({"Generator": "Self-scoring advantage of " + FIRST, "Condition": c, "Metric": k,
                     "Difference": pt(FIRST) - np.mean([pt(m) for m in oth]), "Diff lo": lo, "Diff hi": hi})
for name, r in (("summary", summ), ("grounding", ground), ("agreement", agree)):
    pd.DataFrame(r).to_csv(OUT / f"second_extractor_{name}.csv", index=False)
    print(f"\n{name}\n" + pd.DataFrame(r).round(3).to_string(index=False))
