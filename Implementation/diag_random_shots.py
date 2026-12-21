#!/usr/bin/env python3
"""Experiment: does the few-shot P(Yes) inversion depend on the one fixed example set?

The pipeline shows every participant the same seeded set of k balanced examples. Here each participant gets
their own balanced set, drawn from the training split with a participant-specific seed; everything else
(system prompt, wording, serialization, scoring) is the pipeline's. Scored with next-token P(Yes), one prompt
per forward pass, on the full shared evaluation set (100 cases, 300 controls), for k = 8, 16, 32 and every model.

Rebuilds data, splits and prompts by executing the pipeline's own cells (3, 5, 30, 32, 33) from run_chd_v7.py with
the LLM engine disabled. Writes only to outputs_v7/diagnostics/.
"""
import os, re, time, contextlib, io
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE / "run_chd_v7.py"
OUT = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
SHOTS = [8, 16, 32]

src = PIPE.read_text()
scratch = Path(os.getenv("TMPDIR", "/tmp")) / "chd_diag_out"
code, n_sub = re.subn(r'"out_dir": [^\n]+', f'"out_dir": "{scratch}",', src)
assert n_sub == 1, "out_dir not redirected: this script must never write to outputs_v7/tables or figures"
code = code.replace('CHD_LLM_ENGINE", "hf"', 'CHD_LLM_ENGINE", "none"')
cells = re.split(r'(?=^# %% \[Cell \d+\])', code, flags=re.M)
keep = [c for c in cells if not c.startswith("# %%") or re.match(r"# %% \[Cell (3|5|30|32|33)\]", c)]
g = {"__name__": "diag", "__file__": str(PIPE)}   # lets the pipeline find the project folder
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("\n".join(keep), str(PIPE), "exec"), g)
eval_df, prompt, SYS, TARGET, CONFIG, SEED = (g["eval_df"], g["prediction_prompt"], g["PRED_SYSTEM"], g["TARGET"],
                                              g["CONFIG"], g["SEED"])
MODELS = [m["name"] for m in CONFIG["llm"]["models"] if m["enabled"]]
if os.getenv("DIAG_MODELS"):
    MODELS = os.getenv("DIAG_MODELS").split(",")

# prediction_prompt() calls few_shot_block(k) with the pipeline's fixed seed. Swap in a version whose seed is
# set per participant; the block itself (balance, shuffle, wording) is the pipeline's function.
_fixed_block = g["few_shot_block"]
_current_seed = {"s": SEED}
g["few_shot_block"] = lambda k, seed=None: _fixed_block(k, seed=_current_seed["s"])


def participant_prompt(pos, row, k):
    """P(Yes) prompt whose few-shot examples are drawn with a seed specific to this participant."""
    _current_seed["s"] = SEED + 1 + pos      # distinct from the pipeline's fixed seed
    return prompt(row, k, "yes_no")


# sanity: the per-participant blocks really differ, and the fixed seed reproduces the pipeline prompt
_current_seed["s"] = SEED
CACHE = g["CACHE"]
assert CACHE.get(CACHE.key("Llama-3.2-3B-Instruct", "yesno", SYS, prompt(eval_df.iloc[0], 8, "yes_no"))) is not None, \
    "fixed-seed prompt does not match the pipeline's cached prompt"
assert participant_prompt(0, eval_df.iloc[0], 8) != participant_prompt(1, eval_df.iloc[0], 8)
if os.getenv("DIAG_DRYRUN"):
    print("dry run ok"); raise SystemExit
print(f"Evaluation set: {len(eval_df)} ({int(eval_df[TARGET].sum())} cases); models: {MODELS}", flush=True)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

YES = ["Yes", " Yes", "yes", " yes"]
NO = ["No", " No", "no", " no"]
rows = []
for name in MODELS:
    spec = next(m for m in CONFIG["llm"]["models"] if m["name"] == name)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(spec["hf_id"])
    model = AutoModelForCausalLM.from_pretrained(spec["hf_id"], dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"Loaded {name} in {time.time() - t0:.0f}s", flush=True)
    yid = sorted({tok.encode(w, add_special_tokens=False)[0] for w in YES})
    nid = sorted({tok.encode(w, add_special_tokens=False)[0] for w in NO})
    for k in SHOTS:
        t0 = time.time()
        for pos, (idx, r) in enumerate(eval_df.iterrows()):
            text = tok.apply_chat_template([{"role": "system", "content": SYS},
                                            {"role": "user", "content": participant_prompt(pos, r, k)}],
                                           tokenize=False, add_generation_prompt=True, **spec.get("chat_kwargs", {}))
            enc = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                logits = model(**enc, logits_to_keep=1).logits[0, -1].float()
            pr = torch.softmax(logits, -1)
            py, pn = pr[yid].sum().item(), pr[nid].sum().item()
            rows.append({"Model": name, "Shots": k, "row": idx, "label": int(r[TARGET]), "Age": r["Age"],
                         "seed": SEED + 1 + pos, "P_yes": py, "P_no": pn, "mass": py + pn,
                         "ratio": py / (py + pn) if py + pn > 0 else np.nan})
        print(f"{name} k={k}: {len(eval_df)} prompts in {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "random_shots_per_prompt.csv", index=False)   # checkpoint
    del model; torch.cuda.empty_cache()

df = pd.DataFrame(rows)
df.to_csv(OUT / "random_shots_per_prompt.csv", index=False)

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
fixed = pd.read_csv(HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7" / "tables" / "12b_llm_prediction.csv")
fixed = fixed[fixed["Mode"] == "yes_no"].set_index(["Model", "Shots"])
drivers = pd.read_csv(HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7" / "tables" /
                      "12d_llm_score_drivers.csv")
drivers = drivers[drivers["Mode"] == "yes_no"].set_index(["Model", "Shots"])


def boot_ci(y, p, n=1000, seed=SEED):
    """95% bootstrap interval for AUROC, resampling cases and controls separately."""
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    v = [roc_auc_score(y[b], p[b]) for b in (np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
                                             for _ in range(n))]
    return np.percentile(v, 2.5), np.percentile(v, 97.5)


out = []
for (m, k), x in df.groupby(["Model", "Shots"], sort=False):
    y, p = x["label"].values, x["ratio"].values
    lo, hi = boot_ci(y, p)
    out.append({"Model": m, "Shots": k, "N": len(x),
                "AUROC (fixed set)": fixed.loc[(m, k), "AUROC"],
                "AUROC (per-participant sets)": roc_auc_score(y, p), "95% CI": f"{lo:.3f}-{hi:.3f}",
                "rho age (fixed set)": drivers.loc[(m, k), "rho (Age)"],
                "rho age (per-participant sets)": spearmanr(x["Age"], p)[0],
                "Yes+No mass (median)": x["mass"].median()})
summ = pd.DataFrame(out)
summ.to_csv(OUT / "random_shots_summary.csv", index=False)
pd.set_option("display.width", 250)
print(summ.round(3).to_string(index=False))
