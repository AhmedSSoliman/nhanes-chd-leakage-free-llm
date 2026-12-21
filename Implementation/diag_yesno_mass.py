#!/usr/bin/env python3
"""Diagnostic: how much next-token probability do the models put on Yes/No in the P(Yes) prompts?

For a fixed random subset of the shared evaluation set and each shot count, one prompt per forward pass
(no padding), this records P(Yes variants), P(No variants), their sum, the ratio used by the pipeline, and the
most likely first tokens. The ratio is compared with the pipeline's cached value as a reproduction check.

Rebuilds data, splits and prompts by executing the pipeline's own cells (3, 5, 30, 32, 33) from run_chd_v7.py,
with the LLM engine disabled and figures/tables redirected so nothing in outputs_v7 is touched except the
diagnostics folder written here.
"""
import os, re, sys, json, time, contextlib, io
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE / "run_chd_v7.py"
OUT = HERE.parent / "Outputs-Tables-Figures-Models" / "outputs_v7" / "diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
N_PER_K = int(os.getenv("DIAG_N", "50"))
MODELS = os.getenv("DIAG_MODELS", "Llama-3.2-3B-Instruct,Phi-4-mini-instruct").split(",")
SHOTS = [0, 8, 16, 32]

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
eval_df, CACHE, prompt, SYS, TARGET, CONFIG = (g["eval_df"], g["CACHE"], g["prediction_prompt"], g["PRED_SYSTEM"],
                                               g["TARGET"], g["CONFIG"])
sub = eval_df.sample(N_PER_K, random_state=2095)
print(f"Subset: {len(sub)} participants ({int(sub[TARGET].sum())} cases)", flush=True)

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

YES = ["Yes", " Yes", "yes", " yes"]
NO = ["No", " No", "no", " no"]
rows, tops = [], []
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
        for idx, r in sub.iterrows():
            p_text = prompt(r, k, "yes_no")
            text = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": p_text}],
                                           tokenize=False, add_generation_prompt=True, **spec.get("chat_kwargs", {}))
            enc = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                logits = model(**enc, logits_to_keep=1).logits[0, -1].float()
            pr = torch.softmax(logits, -1)
            py, pn = pr[yid].sum().item(), pr[nid].sum().item()
            cached = CACHE.get(CACHE.key(name, "yesno", SYS, p_text))
            top = torch.topk(pr, 5)
            rows.append({"Model": name, "Shots": k, "row": idx, "label": int(r[TARGET]), "Age": r["Age"],
                         "prompt_tokens": enc["input_ids"].shape[1], "P_yes": py, "P_no": pn, "mass": py + pn,
                         "ratio": py / (py + pn) if py + pn > 0 else np.nan,
                         "ratio_cached": np.nan if cached is None else cached,
                         "top1": tok.decode([top.indices[0].item()]), "top1_p": top.values[0].item()})
            tops.append({"Model": name, "Shots": k, "row": idx,
                         "top5": json.dumps([(tok.decode([i]), round(v, 4)) for i, v in
                                             zip(top.indices.tolist(), top.values.tolist())])})
        print(f"{name} k={k}: {len(sub)} prompts in {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache()

df = pd.DataFrame(rows)
df.to_csv(OUT / "yesno_mass_per_prompt.csv", index=False)
pd.DataFrame(tops).to_csv(OUT / "yesno_top5_tokens.csv", index=False)


def summarise(x):
    """Summary of the Yes/No probability mass and score quality for one model and shot count."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    return pd.Series({
        "n": len(x), "prompt tokens": x["prompt_tokens"].median(),
        "mass median": x["mass"].median(), "mass min": x["mass"].min(), "mass max": x["mass"].max(),
        "share mass < 0.5": (x["mass"] < 0.5).mean(),
        "top1 is Yes/No": x["top1"].str.strip().str.lower().isin(["yes", "no"]).mean(),
        "most common top1": x["top1"].mode().iat[0],
        "max |ratio - cached|": (x["ratio"] - x["ratio_cached"]).abs().max(),
        "AUROC (ratio)": roc_auc_score(x["label"], x["ratio"]),
        "AUROC (P_yes alone)": roc_auc_score(x["label"], x["P_yes"]),
        "rho ratio~Age": spearmanr(x["ratio"], x["Age"])[0],
    })


summ = df.groupby(["Model", "Shots"]).apply(summarise)
summ.to_csv(OUT / "yesno_mass_summary.csv")
pd.set_option("display.width", 250)
print(summ.round(4).to_string())
