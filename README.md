# CHD: leakage-free ML and small open-weight LLMs on NHANES

Detection of prevalent coronary heart disease (CHD) from NHANES survey data (37,079 adults, 48 predictors), with
a leakage-free classical benchmark and four tests of small open-weight language models. The results feed two
papers and one project report. The longer description is in `README.docx`.

## Layout

| Folder | Contents |
|---|---|
| `Dataset/` | `CoronaryHeartDisease.xlsx` (not in git) |
| `Implementation/` | `run_chd_v7.py` (main pipeline) and `CHD_AllModels_v7.ipynb` (the same steps as a notebook); `diag_*.py` follow-up analyses; `submit_*.slurm` job scripts |
| `Implementation/logs/` | Slurm logs (not in git) |
| `Outputs-Tables-Figures-Models/outputs_v7/` | tables, figure data, figures, saved models, LLM response cache, `results_summary.json`, `diagnostics/` (not in git) |
| `Manuscripts/` | `build_all_manuscripts_v7.py` builds the two papers (Paper 1: leakage audit and benchmark; Paper 2: the four language-model experiments) into `Manuscripts/v7/`; `chd_figures.py`, `chd_wordcharts.py` and `wordfig.py` draw the figures; `figure_images.py` saves each paper with figures as images, plus a copy with editable Word charts in `v7/editable_figures/` |
| `Reports/` | `build_report_v7.py` builds the v7 project report |
| `archive/` | v6 papers, notebooks and outputs, older v7 output snapshots, and the separate Papers 3 to 6 from before they were merged into Paper 2 (not in git) |

No path in the code is tied to where the folder sits: scripts find the project folder from their own location
(set `CHD_ROOT` to override).

## Running

Main pipeline (GPU, about 10 minutes with the LLM cache, about 75 minutes without it). It rewrites `outputs_v7/`
and then rebuilds the two papers:

    cd Implementation && sbatch submit_chd_v7.slurm

Follow-up analyses, each writing to `outputs_v7/diagnostics/`:

| Script | What it tests | Job script |
|---|---|---|
| `diag_yesno_mass.py` | Probability mass on Yes and No in the P(Yes) scores | `submit_diag_yesno.slurm` |
| `diag_random_shots.py` | Per-participant instead of fixed few-shot examples | `submit_diag_random_shots.slurm` |
| `diag_small_sample_selection.py` (+ `diag_small_sample_age_only.py`) | Variable selection with 50 training rows up to the full training split | `submit_diag_small_sample.slurm` |
| `diag_critic_structured.py` | Definitions-only and structured prompts for the causal critique | `submit_diag_critic_structured.slurm` |
| `diag_age_by_subgroup.py` | Spread of age and age-only AUROC per subgroup (CPU, run directly) | none |
| `diag_second_extractor.py` | Second claim extractor for explanation faithfulness, with both extractors checked on template explanations (`--check` runs the CPU controls only) | `submit_diag_second_extractor.slurm` |
| `diag_broader_outcome.py` | Checks the CHD label against the public CDC questionnaire files (`labels`, needs internet), then repeats the Paper 1 analyses with a broader outcome (CHD, heart attack or angina) and with stricter controls (`run`), and combines them (`collect`) | `submit_diag_broader_outcome.slurm` |
| `diag_survey_weights.py` | Repeats the Paper 1 prevalence, the discrimination and calibration of the leading models, and the age-adjusted associations with the NHANES examination weights, strata and sampling units (needs `Dataset/cdc_nhanes/DEMO*.xpt` from `diag_broader_outcome.py labels`; CPU, about 5 minutes) | `submit_diag_survey_weights.slurm` |
| `diag_critic_agreement.py` | Bootstrap intervals for the causal critique; blinded form for a second rater and, once it is returned (`diagnostics/second_rater/critic_second_rater_returned.xlsx`), inter-rater agreement (CPU, run directly, before the builder) | none |

Submit every job from `Implementation/`; logs go to `Implementation/logs/`.

Papers and report only (no GPU, about a minute), after any change to the builders:

    python Manuscripts/build_all_manuscripts_v7.py
    python Reports/build_report_v7.py

The papers are generated: edit the builders, never the Word files. Numbers are read from `outputs_v7` at build
time, and the build stops if a rerun reverses a finding stated in the text.

Python environment: `/blue/prismap-ai-core/Ahmed/envs/prismap_digitaltwin_env`.

## Licence

The code is released under the MIT License (see `LICENSE`). It does not cover the NHANES data, which are
public and distributed by the US National Center for Health Statistics.
