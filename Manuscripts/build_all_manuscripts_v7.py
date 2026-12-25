#!/usr/bin/env python3
"""Generate the two Word (.docx) manuscripts of the CHD v7 project.

Reads verified CSV tables and PNG figures directly from:
    CHD/Outputs-Tables-Figures-Models/outputs_v7/

Produces two .docx manuscripts in CHD/Manuscripts/v7/:
    1. Paper1_CHD_LeakageFree_v7.docx   leakage audit and classical benchmark
    2. Paper2_LLM_Evaluation_v7.docx    the four language-model experiments (prediction, variable selection,
                                        causal critique, explanation faithfulness), merged from the former
                                        Papers 2 to 6 on 2026-12-20

Key v7 design guarantees:
    - Zero references to Qwen or any Chinese LLM.
    - All numbers dynamically loaded from verified outputs_v7 CSV tables.
    - Federated learning and hardware implementation are explicitly scoped as
      planned next-phase extensions (future work), not yet implemented.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

import os
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chd_wordcharts import Charts  # noqa: E402
import chd_figures as F  # noqa: E402
from figure_images import save_both  # noqa: E402

BASE = Path(__file__).resolve().parents[1]   # the CHD project folder
OUT_V7 = BASE / "Outputs-Tables-Figures-Models" / "outputs_v7"
TAB = OUT_V7 / "tables"
FIG = OUT_V7 / "figures"
DOC_OUT = Path(os.getenv("CHD_DOC_OUT", str(BASE / "Manuscripts" / "v7")))   # override only for test builds
DOC_OUT.mkdir(parents=True, exist_ok=True)


def set_cell_shading(cell, fill_hex: str) -> None:
    """Apply a solid background shading color to a Word table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


FRONT_MARKER = "[[FRONT-MATTER]]"
SECTION_GROUPS = [("Methodology", re.compile(r"introduction|protocol|cohort|architecture|method", re.I)),
                  ("Discussion", re.compile(r"discussion|future|extension", re.I))]


class DocState:
    """Per-manuscript bookkeeping: native charts, numbering, and every display item for the front section."""

    def __init__(self):
        """Start an empty document state: chart collector, front-section items and table/figure counters."""
        self.charts = Charts()
        self.items = []          # (group, kind, payload, caption)
        self.section = "Results"
        self.n_tab = 0
        self.n_fig = 0


def _group(section_title: str) -> str:
    """Return the front-section group (Proposed methodology, Results or Discussion) for a section heading."""
    for name, rx in SECTION_GROUPS:
        if rx.search(section_title):
            return name
    return "Results"


def _strip_number(caption: str) -> str:
    """Remove a leading 'Table N.' or 'Figure N.' so items can be renumbered automatically."""
    return re.sub(r"^(Table|Figure)\s+\d+\.\s*", "", caption)


def _caption(doc: Document, text: str, italic: bool = True) -> None:
    """Add a centred figure caption paragraph (italic, 9 pt)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.italic = italic
    r.font.size = Pt(9.0)


def _render_native(doc: Document, panels_fn, caption: str) -> None:
    """Draw one native Word figure (charts and/or shapes) from panels_fn, then its caption.

    The figure is written as a text marker here and replaced by real chart XML when the document is saved."""
    try:
        panels = panels_fn()
    except FileNotFoundError as e:   # figure data not exported yet: only tolerated in explicit test builds
        if os.getenv("CHD_ALLOW_MISSING_FIGDATA") != "1":
            raise
        doc.add_paragraph(f"[FIGURE DATA MISSING: {Path(str(e).split(' is missing')[0]).name}]")
        _caption(doc, caption)
        return
    doc.add_paragraph(doc._chd.charts.marker(panels))
    _caption(doc, caption)


def add_native_figure(doc: Document, panels_fn, caption: str) -> None:
    """Native Word figure (charts with embedded data, or editable shapes). panels_fn builds fresh panels."""
    st = doc._chd
    st.n_fig += 1
    cap = f"Figure {st.n_fig}. {_strip_number(caption)}"
    st.items.append((_group(st.section), "native", panels_fn, cap))
    _render_native(doc, panels_fn, cap)


def shaded_matrix(doc: Document, df: pd.DataFrame, vmin: float, vmax: float, fmt: str = "{:.2f}",
                  title: str = None, diverging: bool = True) -> None:
    """Matrix as an editable Word table with cell shading (heat map)."""
    if title:
        pt = doc.add_paragraph()
        pt.paragraph_format.space_before = Pt(4)
        rt = pt.add_run(title)
        rt.bold = True
        rt.font.size = Pt(8.5)
    tbl = doc.add_table(rows=len(df) + 1, cols=len(df.columns) + 1)
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    def colour(v):
        """Map a value to a hex fill colour on the table's colour scale (white for missing values)."""
        if pd.isna(v):
            return "FFFFFF"
        t = min(1.0, max(0.0, (v - vmin) / (vmax - vmin))) if vmax > vmin else 0.5
        if diverging:                       # blue (low) - white - red (high)
            a, b = ((46, 134, 193), (255, 255, 255)) if t < 0.5 else ((255, 255, 255), (192, 57, 43))
            u = t * 2 if t < 0.5 else (t - 0.5) * 2
        else:                               # white - blue
            a, b, u = (255, 255, 255), (46, 134, 193), t
        return "".join(f"{int(round(x + (y - x) * u)):02X}" for x, y in zip(a, b))

    def put(cell, text, bold=False, size=7.5, fill=None):
        """Write text into a table cell with the given size, weight and optional background fill."""
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.bold = bold
        r.font.size = Pt(size)
        if fill:   # white text on dark shading
            lum = 0.299 * int(fill[0:2], 16) + 0.587 * int(fill[2:4], 16) + 0.114 * int(fill[4:6], 16)
            if lum < 140:
                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    put(tbl.rows[0].cells[0], "")
    for j, c in enumerate(df.columns, start=1):
        put(tbl.rows[0].cells[j], str(c), bold=True, size=7)
    for i, (idx, row) in enumerate(df.iterrows(), start=1):
        put(tbl.rows[i].cells[0], str(idx), bold=True, size=7)
        for j, v in enumerate(row, start=1):
            fill = colour(v)
            set_cell_shading(tbl.rows[i].cells[j], fill)
            put(tbl.rows[i].cells[j], "" if pd.isna(v) else fmt.format(v), fill=fill)


def add_table_figure(doc: Document, render_fn, caption: str) -> None:
    """A figure drawn as shaded, editable Word tables (heat maps, confusion matrices)."""
    st = doc._chd
    st.n_fig += 1
    cap = f"Figure {st.n_fig}. {_strip_number(caption)}"
    st.items.append((_group(st.section), "tablefig", render_fn, cap))
    render_fn(doc)
    _caption(doc, cap)


def _bullets(doc: Document, items: list) -> None:
    """Add each string in items as a bulleted paragraph."""
    for t in items:
        doc.add_paragraph(t, style="List Bullet")


P2_SUPPLEMENT = [5, 6, 7, 11, 13, 17]     # diagnostic tables of Paper 2 that go to the supplementary material


def to_supplement(doc: Document, numbers: list) -> dict:
    """Renumber the tables in `numbers` as S1, S2, ... and the others consecutively, in the captions and in every in-text
    citation, then move the supplementary tables to the end under their own heading. Returns {old: new} labels."""
    st = doc._chd
    main = [n for n in range(1, st.n_tab + 1) if n not in numbers]
    new = {**{n: str(i) for i, n in enumerate(main, 1)}, **{n: f"S{i}" for i, n in enumerate(numbers, 1)}}
    cite_rx = re.compile(r"\bTable(s?) (\d+(?:(?:, | and )\d+)*)\b")

    def renumber(text: str) -> str:
        """Apply the new numbers to every 'Table n' and 'Tables n and m' in a text."""
        return cite_rx.sub(lambda m: f"Table{m[1]} " + re.sub(r"\d+", lambda d: new[int(d[0])], m[2]), text)

    for p in doc.paragraphs:
        for run in p.runs:
            if "Table" in run.text:
                run.text = renumber(run.text)
    st.items = [(g, k, pl, renumber(c) if k == "table" else c) for g, k, pl, c in st.items]
    doc._blocks = {renumber(k): v for k, v in doc._blocks.items()}
    st.supplement = [f"Table S{i}" for i in range(1, len(numbers) + 1)]
    if not getattr(doc, "_template", False):           # the template builder writes them to a separate file instead
        add_heading(doc, "Supplementary material", level=1, track=False)
        for label in st.supplement:
            for el in doc._blocks[label]:
                doc.element.body.insert(len(doc.element.body) - 1, el)
    return {f"Table {k}": f"Table {v}" for k, v in new.items()}


def check_pointers(doc: Document, expected: dict) -> None:
    """Every table and figure must be cited in the text, and the fixed numbers in the text must match the captions."""
    st = doc._chd
    caps = {c.split(".")[0]: c for *_, c in st.items}
    for label, words in expected.items():
        assert words in caps[label], f"{label} is not the expected display: {caps[label]}"
    text = " ".join(p.text for p in doc.paragraphs if p.text not in caps.values())
    cited = {("Table" if k.startswith("Table") else "Figure", int(n)) for k, a in
             re.findall(r"(Tables?|Figures?) ((?:\d+(?:, | and )?)+)", text) for n in re.findall(r"\d+", a)}
    missing = [c for c in caps if (c.split()[0], int(c.split()[1])) not in cited]
    assert not missing, f"never cited in the text: {missing}"


def finish(doc: Document, out: Path, overview: dict) -> Path:
    """Write the front section (overview + copies of all display items), move it under the title, and save
    two files: figures as images (out) and figures as editable Word charts (editable_figures/)."""
    st = doc._chd
    body = doc.element.body
    n_before = len(body)              # body ends with sectPr; new content is inserted just before it
    add_heading(doc, "Overview of the Manuscript", level=1, track=False)
    add_heading(doc, "Brief", level=2, track=False)
    doc.add_paragraph(overview["brief"])
    add_heading(doc, "Proposed work", level=2, track=False)
    doc.add_paragraph(overview["proposed"])
    add_heading(doc, "Contributions", level=2, track=False)
    _bullets(doc, overview["contributions"])
    add_heading(doc, "Interpretation", level=2, track=False)
    for para in ([overview["interpretation"]] if isinstance(overview["interpretation"], str)
                 else overview["interpretation"]):
        doc.add_paragraph(para)
    add_heading(doc, "Tables and figures of the full manuscript", level=2, track=False)
    doc.add_paragraph(
        f"Copies of every display item ({st.n_tab} table{'s' if st.n_tab != 1 else ''}, "
        f"{st.n_fig} figure{'s' if st.n_fig != 1 else ''}), grouped by the section in which they appear. "
        "Numbers match the main text.")
    for group in ["Methodology", "Results", "Discussion"]:
        its = [it for it in st.items if it[0] == group]
        if not its:
            continue
        add_heading(doc, {"Methodology": "Proposed methodology", "Results": "Results",
                          "Discussion": "Discussion"}[group], level=3, track=False)
        for _, kind, payload, cap in its:
            if kind == "table":
                df, max_rows = payload
                _render_table(doc, df, cap, max_rows)
            elif kind == "native":
                _render_native(doc, payload, cap)
            else:
                payload(doc)
                _caption(doc, cap)
    doc.add_page_break()
    kids = list(body)
    new = [el for el in kids[n_before - 1:] if not el.tag.endswith("}sectPr")]
    marker = next(p for p in doc.paragraphs if p.text == FRONT_MARKER)
    for el in new:
        marker._p.addprevious(el)
    marker._p.getparent().remove(marker._p)
    return save_both(doc, st.charts, out)


def init_doc(title: str, subtitle: str, authors: str = "Ahmed Soliman et al.") -> Document:
    """Create a styled Word Document with clean academic typography and title block."""
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.15

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(4)
    r = p_title.add_run(title)
    r.bold = True
    r.font.size = Pt(15)
    r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    if subtitle:
        p_sub = doc.add_paragraph()
        p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_sub.paragraph_format.space_after = Pt(4)
        rs = p_sub.add_run(subtitle)
        rs.italic = True
        rs.font.size = Pt(10.5)
        rs.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(10)
    ra = p_auth.add_run(authors)
    ra.font.size = Pt(10)
    doc._chd = DocState()
    doc.add_paragraph(FRONT_MARKER)
    return doc


def add_heading(doc: Document, text: str, level: int = 1, track: bool = True) -> None:
    """Add a styled section heading (level-1 headings set the section used to group display items)."""
    if track and level == 1 and text != "Abstract" and hasattr(doc, "_chd"):
        doc._chd.section = text
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)


def add_abstract(doc: Document, text: str, keywords: str) -> None:
    """Add a formatted Abstract and Keywords block."""
    add_heading(doc, "Abstract", level=1)
    p = doc.add_paragraph(text)
    p.paragraph_format.left_indent = Inches(0.2)
    p.paragraph_format.right_indent = Inches(0.2)
    pk = doc.add_paragraph()
    pk.paragraph_format.left_indent = Inches(0.2)
    rk = pk.add_run("Keywords: ")
    rk.bold = True
    pk.add_run(keywords)


def add_df_table(doc: Document, df: pd.DataFrame, caption: str, max_rows: int = None) -> None:
    """Numbered, editable Word table; also recorded for the front section."""
    st = doc._chd
    st.n_tab += 1
    cap = f"Table {st.n_tab}. {_strip_number(caption)}"
    st.items.append((_group(st.section), "table", (df, max_rows), cap))
    n = len(doc.element.body)
    _render_table(doc, df, cap, max_rows)
    if not hasattr(doc, "_blocks"):
        doc._blocks = {}
    doc._blocks[f"Table {st.n_tab}"] = [e for e in list(doc.element.body)[n - 1:] if not e.tag.endswith("}sectPr")]


def _render_table(doc: Document, df: pd.DataFrame, caption: str, max_rows: int = None) -> None:
    """Render a pandas DataFrame as a styled Word table with header shading."""
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(6)
    p_cap.paragraph_format.space_after = Pt(2)
    rc = p_cap.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9.5)

    sub = (df if max_rows is None else df.head(max_rows)).copy()      # no silent cut: every row unless asked
    sub.columns = ["" if str(c).startswith("Unnamed") else c for c in sub.columns]
    tbl = doc.add_table(rows=1 + len(sub), cols=len(sub.columns))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    for j, col in enumerate(sub.columns):
        cell = tbl.rows[0].cells[j]
        set_cell_shading(cell, "1B365D")
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run(str(col))
        run.bold = True
        run.font.size = Pt(8.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, (_, row) in enumerate(sub.iterrows(), start=1):
        bg = "F4F7FA" if i % 2 == 0 else "FFFFFF"
        for j, val in enumerate(row):
            cell = tbl.rows[i].cells[j]
            set_cell_shading(cell, bg)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            if isinstance(val, float):
                txt = f"{val:.3f}" if pd.notna(val) else ""
            else:
                txt = str(val) if pd.notna(val) else ""
            run = p.add_run(txt)
            run.font.size = Pt(8.5)

    widths = df.attrs.get("widths")       # optional column widths in inches; also repeats the header on each page
    if widths:
        assert len(widths) == len(sub.columns)
        tbl.autofit = False
        for j, w in enumerate(widths):
            tbl.columns[j].width = Inches(w)
            for c in tbl.columns[j].cells:
                c.width = Inches(w)
                for r in c.paragraphs[0].runs:
                    r.font.size = Pt(df.attrs.get("font", 8.5))
        tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for r in tbl.rows:
            r._tr.get_or_add_trPr().insert(0, OxmlElement("w:cantSplit"))


def leaderboard_table(df_uni: pd.DataFrame) -> pd.DataFrame:
    """Readable version of 16a_unified_leaderboard.csv for the papers (every row kept)."""
    short = {"Phi-4-mini-instruct": "Phi-4-mini", "Llama-3.2-3B-Instruct": "Llama-3.2-3B", "MedGemma-4B-IT": "MedGemma-4B",
             "Gemma-3-4B-IT": "Gemma-3-4B"}

    def name(m):
        """Short display name for a leaderboard row, e.g. 'Phi-4-mini, P(Yes), 0-shot'."""
        if " | " not in m:
            return m
        model, mode, shots = m.split(" | ")
        return f"{short[model]}, {({'yes_no': 'P(Yes)', 'verbalized': 'stated'})[mode]}, {shots}"

    ref = df_uni["Model"] == "Logistic regression (L2)"
    out = pd.DataFrame({
        "Model": df_uni["Model"].map(name), "Type": df_uni["Family"].replace({"Open-weight LLM": "LLM", "Classical ML": "Classical"}),
        "AUROC (95% CI)": [f"{a:.3f} ({c.replace('-', ' to ')})" for a, c in zip(df_uni["AUROC"], df_uni["AUROC 95% CI"])],
        "AUPRC": df_uni["AUPRC"], "Brier, recalibrated": df_uni["Brier (recalibrated)"],
        "AUROC difference vs logistic (95% CI)": ["reference" if r else f"{round(d, 3) + 0.0:+.3f} ({c})" for r, d, c in
                                                 zip(ref, df_uni["Delta AUROC vs logistic"], df_uni["Delta 95% CI"])],
        "p": ["" if r else "<0.002" if v < 0.002 else f"{v:.3f}" for r, v in zip(ref, df_uni["p (vs logistic)"])]})
    out.attrs["widths"] = [1.62, 0.65, 1.28, 0.5, 0.72, 1.45, 0.48]
    out.attrs["font"] = 7.5
    return out


PRED_NOTE = ("P(Yes): next-token probability; stated: probability written by the model. Unparsed answers are left out. "
             "Intervals use 500 bootstrap draws. Brier scores are raw and specific to this case-enriched set.")


def prediction_table(df_pred: pd.DataFrame) -> pd.DataFrame:
    """Readable version of 12b_llm_prediction.csv (every row kept). The equivalent-rows column is left out: it is 100,
    the smallest training size tested, for every configuration."""
    assert (df_pred["Equivalent labelled rows (LR)"] == 100).all()
    out = pd.DataFrame({
        "Model": df_pred["Model"], "Scoring": df_pred["Mode"].map({"yes_no": "P(Yes)", "verbalized": "Stated"}),
        "Shots": df_pred["Shots"].astype(str), "Parsed": [f"{100 * v:.1f}%" for v in df_pred["Parsed"]],
        "AUROC (95% CI)": [f"{a:.3f} ({c.replace('-', ' to ')})" for a, c in zip(df_pred["AUROC"], df_pred["AUROC 95% CI"])],
        "Brier, raw": df_pred["Brier"].map("{:.3f}".format)})
    out.attrs["widths"] = [1.9, 0.8, 0.6, 0.8, 1.7, 0.9]
    return out


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.2) -> None:
    """Embed a PNG figure with a centered caption if the file exists."""
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.0)


def generate_v7_figure1(model_names: list[str]) -> Path:
    """Generate an updated, Qwen-free Figure 1 architectural diagram for Paper 2."""
    out_png = FIG / "fig00_v7_study_design.png"
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # Top reference box
    top_box = patches.FancyBboxPatch(
        (0.4, 4.95), 10.2, 1.15, boxstyle="round,pad=0.12",
        facecolor="#EBF3FA", edgecolor="#1B5E99", linewidth=1.6
    )
    ax.add_patch(top_box)
    ax.text(5.5, 5.80, "Reference Baseline (Leakage-Free Classical ML, NHANES n = 37,079)",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#102A43")
    ax.text(5.5, 5.42, "Learning curves (L2 Logistic Regression & XGBoost)  |  Data-driven & clinical variable rankings",
            ha="center", va="center", fontsize=9.2, color="#334E68")
    ax.text(5.5, 5.14, "Age-adjusted associations with reverse-causation signatures  |  TreeSHAP attributions",
            ha="center", va="center", fontsize=9.2, color="#334E68")

    # Middle banner
    models_str = ", ".join(model_names)
    ax.text(5.5, 4.55, f"Four Experiments Across Non-Chinese Open-Weight Small LLMs ({models_str})",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#102A43")

    subsystems = [
        ("A. Prediction", "Serialized participant\n0, 8, 16, 32 shots\nVerbalized prob & P(Yes)",
         "Baseline Reference", "LR 100 rows: AUROC 0.727\nLR 1,000 rows: AUROC 0.791"),
        ("B. Variable Selection", "Importance from variable\nname and unit only\nTop-k test AUROC",
         "Baseline Reference", "Clinical prior: 0.840 (k=4)\nLASSO: 0.854 (k=4)"),
        ("C. Causal Critique", "Classify 21 observed\nassociations (5 classes)\nCohen's kappa",
         "Baseline Reference", "Cholesterol, pulse, BP:\nreverse causation traps"),
        ("D. Faithfulness", "Explain risk prediction\nwith or without SHAP\nClaims scored vs SHAP",
         "Baseline Reference", "Low cholesterol raises\nmodel's predicted risk"),
    ]

    xs = [0.4, 2.98, 5.56, 8.14]
    for x, (t1, b1, t2, b2) in zip(xs, subsystems):
        cx = x + 1.23
        ax.annotate("", xy=(cx, 3.85), xytext=(cx, 4.35),
                    arrowprops=dict(arrowstyle="->", color="#486581", lw=1.4))
        box1 = patches.FancyBboxPatch(
            (x, 2.25), 2.46, 1.55, boxstyle="round,pad=0.1",
            facecolor="#FFFFFF", edgecolor="#627D98", linewidth=1.2
        )
        ax.add_patch(box1)
        ax.text(cx, 3.55, t1, ha="center", va="center", fontsize=10, fontweight="bold", color="#102A43")
        ax.text(cx, 2.82, b1, ha="center", va="center", fontsize=8.8, color="#334E68", linespacing=1.45)

        ax.annotate("", xy=(cx, 1.65), xytext=(cx, 2.18),
                    arrowprops=dict(arrowstyle="->", color="#486581", lw=1.4))
        box2 = patches.FancyBboxPatch(
            (x, 0.55), 2.46, 1.05, boxstyle="round,pad=0.1",
            facecolor="#F8FAFC", edgecolor="#829AB1", linewidth=1.1
        )
        ax.add_patch(box2)
        ax.text(cx, 1.35, t2, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#243B53")
        ax.text(cx, 0.88, b2, ha="center", va="center", fontsize=8.4, color="#486581", linespacing=1.35)

    ax.text(5.5, 0.18,
            "Deterministic decoding (bf16); responses cached; shared 400-participant test set; fixed non-Chinese claim extractor (Phi-4-mini-instruct).",
            ha="center", va="center", fontsize=8.5, style="italic", color="#486581")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close()
    return out_png


def _ix(df: pd.DataFrame) -> pd.DataFrame:
    """Tables whose first column holds row labels (saved index or a name column): make it the index."""
    return df.set_index(df.columns[0]) if df[df.columns[0]].dtype == object else df


def _rng(vals, fmt="{:.2f}") -> str:
    """Format a set of values as 'low to high' (or a single value when they are all equal)."""
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if abs(hi - lo) < 1e-12 else f"{fmt.format(lo)} to {fmt.format(hi)}"


def overview_p1(summary, df_proto, df_bench, df_temp, df_assoc, df_port, df_ref) -> dict:
    """Text of Paper 1's front section (brief, proposed work, contributions, interpretation), from the result tables."""
    proto, bench = _ix(df_proto), _ix(df_bench)
    temp, a = _ix(df_temp), df_assoc.set_index("Variable")
    orig, nm = proto.iloc[0], proto.iloc[1]
    best = bench.index[0]
    lr = bench.loc["Logistic regression (L2)"]
    xgb = bench.loc["XGBoost"] if "XGBoost" in bench.index else bench.loc[best]
    rc_vars = df_ref.loc[df_ref["Reference"] == "reverse_causation", "Variable"]
    inv = a.loc[[v for v in rc_vars if v in a.index]]
    inv = inv[(inv["Upper"] < 1) & (inv["Contrast"] == "per SD")].sort_values("OR")
    tl = temp.loc["Logistic regression (L2)"]
    OF = outcome_facts()
    WF = weights_facts()["models"]
    return {
        "brief": (
            f"Some heart disease models are reported to be almost perfectly accurate, a result that can arise when the "
            f"classes are balanced before the data are split. We measure this effect in NHANES, where AUROC is "
            f"{orig['AUROC']:.3f} with leakage and {nm['AUROC']:.3f} without it, and we set a leakage-free benchmark on "
            f"{summary['n']:,} adults. {best} reaches AUROC {bench.loc[best, 'AUROC']:.3f}; a simple logistic regression "
            f"reaches {lr['AUROC']:.3f} with better calibration. Inverse associations for cholesterol and related measures "
            f"likely reflect treatment after diagnosis, so these models detect existing disease and do not estimate "
            f"causal risk."),
        "proposed": (
            f"We propose a leakage-free benchmark for detecting prevalent coronary heart disease (CHD) from routine "
            f"NHANES survey data ({summary['n']:,} adults, {summary['cases']:,} with CHD, {len(summary['predictors'])} "
            f"predictors). It is accompanied by an audit of how class balancing applied before the train-test split "
            f"changes the evidence. Seven model families are compared under one set of folds. The leading models are "
            f"then checked for calibration, clinical net benefit, subgroup behavior, reverse causation, and stability "
            f"over later survey cycles."),
        "contributions": [
            f"We quantify the leakage. Resampling before the split gives accuracy {orig['Accuracy']:.3f} and AUROC "
            f"{orig['AUROC']:.3f}, whereas applying NearMiss-2 to the training data only and testing at natural "
            f"prevalence gives AUROC {nm['AUROC']:.3f} and precision {nm['Precision']:.3f}.",
            f"A leakage-free five-fold benchmark with bootstrap confidence intervals gives AUROC "
            f"{bench.loc[best, 'AUROC']:.3f} ({bench.loc[best, 'AUROC 95% CI']}) for {best} and "
            f"{lr['AUROC']:.3f} ({lr['AUROC 95% CI']}) for L2 logistic regression.",
            f"Calibration and decision-curve analysis show a calibration slope of {lr['Calibration slope']:.3f} and "
            f"calibration-in-the-large of {lr['Calibration-in-the-large']:+.3f} for logistic regression, against "
            f"{xgb['Calibration slope']:.3f} and {xgb['Calibration-in-the-large']:+.3f} for XGBoost.",
            "After age adjustment, variables that treatment lowers after diagnosis are inversely associated with CHD "
            "(reverse causation), with "
            + ", ".join(f"{v} OR {r['OR']:.2f} ({r['Lower']:.2f}-{r['Upper']:.2f}) {r['Contrast']}"
                        for v, r in inv.iterrows()) + ".",
            f"On later survey cycles, logistic regression keeps an AUROC of {tl['AUROC']:.3f} and a calibration slope "
            f"of {tl['Calibration slope']:.3f}.",
            f"The main findings hold when self-reported heart attack and angina are added to the outcome "
            f"({OF['broad']['cases']:,} cases; XGBoost AUROC {OF['broad']['xgb']['AUROC']:.3f}).",
            f"With the NHANES survey weights, XGBoost reaches AUROC {WF.loc[('XGBoost', 'weighted'), 'AUROC']:.3f} and "
            f"logistic regression {WF.loc[('Logistic regression (L2)', 'weighted'), 'AUROC']:.3f}; XGBoost then has the "
            "calibration slope closer to 1 and logistic regression the calibration-in-the-large closer to 0.",
            f"The linear models are exported in portable form (C header and JSON) and reproduce the pipeline to within "
            f"{df_port['Max |difference|, float64'].max():.1e} in double precision.",
        ],
        "interpretation": [
            "The high accuracy reported after pre-split resampling is an artifact of the protocol. When the test data "
            "keep their natural prevalence, the same approach finds few true cases among the participants it flags.",
            f"Without leakage, a regularized logistic regression comes within {bench.loc[best, 'AUROC'] - lr['AUROC']:.3f} "
            f"AUROC of the best model and its calibration is closer to ideal, which makes a simple, portable model a "
            f"reasonable choice. Inverse associations for cholesterol and related measures likely reflect treatment after "
            f"diagnosis. The models detect existing disease and should not be read as estimates of causal risk.",
        ],
    }


def overview_p2(model_names, df_pred, df_topk, df_critic, df_faith, df_uni, eff, ss, cs) -> dict:
    """Text of Paper 2's front section, summarising all four LLM experiments from the result tables."""
    ssm = ss["means10"].loc[50:250]
    yn = df_pred[df_pred["Mode"] == "yes_no"]
    rs = rs_facts(TAB.parent / "diagnostics", yn[yn["AUROC"] < 0.5]["Model"].mode().iat[0])
    best = df_pred.loc[df_pred["AUROC"].idxmax()]
    lr100 = eff.xs("Logistic regression (L2)", level=0)[("AUROC (eval set)", "mean")].loc[100]
    inv = yn[yn["AUROC"] < 0.5]
    t = df_topk.set_index(["Learner", "Ranking"])["10"]
    llm10 = t[[i for i in t.index if i[0] == "Logistic regression" and i[1].startswith("LLM-Select")]]
    las10 = t.loc[("Logistic regression", "LASSO")]
    crit = _ix(df_critic)
    kappa = crit["Cohen's kappa"].values
    f = df_faith
    g, u = f[f["Condition"] == "grounded"], f[f["Condition"] == "ungrounded"]
    uni = _ix(df_uni)
    return {
        "brief": (
            f"We test four small open-weight language models on four tabular CHD tasks, each against a classical "
            f"reference. As predictors they come close to logistic regression trained on 100 rows (best AUROC "
            f"{best['AUROC']:.3f}) but fall short of age alone ({age_vs_llm()['age']:.3f}), and few-shot prompting "
            f"can erase their signal. Results are better where the task rests on prior knowledge or on information "
            f"supplied in the prompt. When ranking variables without data, the models reach a top-10 AUROC of "
            f"{_rng(llm10.values, '{:.3f}')} against {las10:.3f} for LASSO, although with up to 250 labelled rows age "
            f"alone does better than their rankings. They also explain a model well from its SHAP values. As judges of "
            f"causal structure they are not reliable (kappa {_rng(kappa)}, and {_rng(cs['main'])} with a structured "
            f"prompt)."),
        "proposed": (
            f"We propose a baseline-anchored evaluation of small open-weight language models ({', '.join(model_names)}) "
            "as tools for tabular clinical work on NHANES CHD data. Four experiments cover prediction, variable "
            "selection, causal critique and explanation faithfulness. Each is measured against a leakage-free "
            "classical reference on the same participants."),
        "contributions": [
            "The framework comprises four experiments in which every language-model result has a classical counterpart "
            "(learning curves, data-driven rankings, reference causal labels, TreeSHAP attributions).",
            f"In prediction, the best configuration ({best['Model']}, "
            f"{'next-token P(Yes)' if best['Mode'] == 'yes_no' else 'stated probability'}, {int(best['Shots'])} shots) reaches "
            f"AUROC {best['AUROC']:.3f}, close to logistic regression trained on 100 labelled rows ({lr100:.3f}). "
            f"The top model on the shared set is {uni.index[0]} ({uni['AUROC'].iloc[0]:.3f}), and no language-model "
            f"configuration beats logistic regression on age alone ({age_vs_llm()['age']:.3f}).",
            f"Few-shot prompting erased the signal of {inv['Model'].mode().iat[0]}. Its P(Yes) AUROC was "
            f"{rs['auc'].min():.3f} to {rs['auc'].max():.3f} with a different example set per participant, and as "
            f"low as {inv['AUROC'].min():.3f} with one fixed set.",
            f"In variable selection from names and units alone, top-10 logistic regression reached AUROC "
            f"{_rng(llm10.values, '{:.3f}')} for the language models against {las10:.3f} for LASSO. With 50 to 250 "
            f"training rows the values were {_rng(ssm['Language models (mean of 4)'], '{:.3f}')} against "
            f"{_rng(ssm['LASSO'], '{:.3f}')} for LASSO, {_rng(ssm['Clinical prior'], '{:.3f}')} for a clinical prior "
            f"and {ssm['Age only'].iloc[0]:.3f} for age alone.",
            f"In the causal critique, Cohen's kappa was {_rng(kappa)}, and no model labelled the "
            f"cholesterol association as reverse causation." if not crit["Cholesterol labelled reverse causation"].any()
            else f"In the causal critique, Cohen's kappa was {_rng(kappa)}.",
            f"The critique was sensitive to the prompt. A structured prompt raised kappa to {_rng(cs['main'])}, but across "
            f"{len(cs['orders'])} category orders each model kept the same label for only {cs['stable'].min()} to "
            f"{cs['stable'].max()} of {cs['n']} associations.",
            f"Explanations grounded in SHAP had a top-5 claim precision of {_rng(g['Claim precision (top 5)'])}, "
            f"against {_rng(u['Claim precision (top 5)'])} without SHAP values, and their share of unsupported claims was "
            f"{_rng(g['Unsupported claims'])} against {_rng(u['Unsupported claims'])}. A second, independent claim "
            f"extractor confirmed the gain in precision for every model.",
        ],
        "interpretation": (
            "Small open-weight models are weak tabular predictors that rank participants less well than age alone. They are "
            "useful where the task rests on prior knowledge or on information handed to them, as when they rank "
            "variables without data or explain a model whose attributions they are given. An analyst's list supplies the "
            "same prior knowledge equally well, however, and with very few labelled rows age alone does better. The "
            "models are not reliable judges of causal structure. Because few-shot prompting can erase what predictive "
            "signal they have, each configuration must be checked before use."),
    }


def age_vs_llm() -> dict:
    """Age-only logistic regression against every LLM configuration on the shared 400-participant set (table 16a)."""
    u = pd.read_csv(TAB / "16a_unified_leaderboard.csv").set_index("Model")
    llm = u[u["Family"] == "Open-weight LLM"]
    age = u.loc["Age only (logistic)"]
    assert (llm["AUROC"] < age["AUROC"]).all(), "an LLM now beats age alone: rewrite the Paper 2 age sentences"
    return {"age": age["AUROC"], "ci": age["AUROC 95% CI"].replace("-", " to "), "best": llm["AUROC"].max()}


def outcome_facts() -> dict:
    """Outcome check against the CDC files and the outcome-definition analysis (diag_broader_outcome.py)."""
    d = TAB.parent / "diagnostics" / "broader_outcome"
    lab = pd.read_csv(d / "label_check.csv", index_col=0)["value"]
    runs = pd.read_csv(d / "summary.csv").set_index(["Definition", "Model"])
    assoc = pd.read_csv(d / "associations.csv", index_col=[0, 1])
    assert lab["label mismatches"] == lab["age mismatches"] == lab["sex mismatches"] == 0
    out = {"lab": lab, "runs": runs, "assoc": assoc}
    for k in ("chd", "broad", "strict"):
        r = runs.loc[k]
        out[k] = {"n": int(r["n"].iloc[0]), "cases": int(r["Cases"].iloc[0]), "xgb": r.loc["XGBoost"],
                  "lr": r.loc["Logistic regression (L2)"], "leaky": r["Leaky AUROC"].iloc[0],
                  "fixed": r["Corrected AUROC"].iloc[0]}
        # The papers say that the main findings hold under every definition: check each of them.
        inverse = [f"{v}" for v in ("Total-Cholesterol", "Systolic", "X60-sec-pulse")]
        assert (assoc.loc[[(v, "per SD") for v in inverse], f"Upper {k}"] < 1).all()
        assert out[k]["leaky"] > 0.95 and out[k]["fixed"] < 0.70
        assert abs(out[k]["xgb"]["AUROC"] - out[k]["lr"]["AUROC"]) < 0.01
        assert abs(out[k]["lr"]["Calibration slope"] - 1) < abs(out[k]["xgb"]["Calibration slope"] - 1)
    return out


def weights_facts() -> dict:
    """Survey-weights sensitivity analysis (Implementation/diag_survey_weights.py)."""
    d = TAB.parent / "diagnostics" / "survey_weights"
    models = pd.read_csv(d / "models.csv").set_index(["Model", "Weighting"])
    prev = pd.read_csv(d / "prevalence.csv").set_index("Weighting")
    assoc = pd.read_csv(d / "associations.csv", index_col=0)
    chk = pd.read_csv(d / "weights_check.csv", index_col=0)["value"]
    for v in ("Total-Cholesterol", "Systolic", "X60-sec-pulse"):        # the text says the inverse associations remain
        assert assoc.loc[v, "Upper weighted"] < 1
    return {"models": models, "prev": prev, "assoc": assoc, "check": chk}


def weights_table(wf: dict) -> pd.DataFrame:
    """Unweighted and survey-weighted discrimination and calibration of the out-of-fold predictions."""
    rows = []
    for (m, how), r in wf["models"].iterrows():
        ci = lambda k: "" if pd.isna(r.get(f"{k} lower")) else f" ({r[f'{k} lower']:.3f} to {r[f'{k} upper']:.3f})"
        rows.append({"Model": m, "Weighting": how, "AUROC": f"{r['AUROC']:.3f}{ci('AUROC')}",
                     "Calibration slope": f"{r['Calibration slope']:.3f}{ci('Calibration slope')}",
                     "Calibration-in-the-large": f"{r['Calibration-in-the-large']:+.3f}{ci('Calibration-in-the-large')}"})
    return pd.DataFrame(rows)


def outcome_table(of: dict) -> pd.DataFrame:
    """Main results under the three outcome definitions, shared by Paper 1 and the project report."""
    names = {"chd": "CHD (main analysis)", "broad": "CHD, heart attack or angina",
             "strict": "CHD; controls without heart attack or angina"}
    return pd.DataFrame([{"Outcome definition": names[k], "n": f"{of[k]['n']:,}", "Cases": f"{of[k]['cases']:,}",
                          "AUROC, resampled before split": f"{of[k]['leaky']:.3f}",
                          "AUROC, NearMiss-2 in training data only": f"{of[k]['fixed']:.3f}",
                          "Model": lab_, "AUROC (95% CI)": f"{r['AUROC']:.3f} ({r['AUROC 95% CI'].replace('-', ' to ')})",
                          "Calibration slope": f"{r['Calibration slope']:.3f}",
                          "AUROC, later cycles": f"{r['Temporal AUROC']:.3f}"}
                         for k in names for lab_, r in (("XGBoost", of[k]["xgb"]), ("Logistic regression (L2)", of[k]["lr"]))])


def shared_limits() -> list[str]:
    """Limitations that apply to both papers."""
    lab = outcome_facts()["lab"]
    either, n0 = int(lab["controls with either"]), int(lab["participants"] - lab["cases"])
    return [
        "All results come from one data source, NHANES. Validation on later survey cycles tests stability over time "
        "but is not external validation, and the findings have not been checked in another population or health system.",
        "NHANES records whether a participant has ever been told they had CHD. Every model here therefore detects "
        "existing disease, and none of the results describe the risk of future events.",
        f"The outcome is one self-reported questionnaire item (MCQ160C) that was not verified against medical records. "
        f"Heart attack and angina are asked about separately, and {either:,} of the {n0:,} participants without reported CHD "
        f"({either / n0:.1%}) reported one or both ({int(lab['controls with heart attack']):,} heart attack, "
        f"{int(lab['controls with angina']):,} angina).",
        f"The study file holds {int(lab['participants']):,} of the {int(lab['adults in NHANES']):,} adults aged 20 years or "
        f"older in these nine cycles. The {int(lab['adults left out']):,} adults who are absent from it were older on average "
        f"({lab['mean age, left out']:.1f} against {lab['mean age, study']:.1f} years) and reported CHD slightly more often "
        f"({lab['CHD prevalence, left out']:.1%} against {lab['CHD prevalence, study']:.1%}), so the sample is not fully "
        f"representative of the survey.",
    ]


LLM_LIMITS = [
    "Four small open-weight models were tested, each with one prompt template per task and greedy decoding. Other "
    "wording, larger models or other decoding settings may give different results.",
]


def add_limitations(doc: Document, number: str, items: list[str]) -> None:
    """Numbered limitations subsection placed at the end of the discussion."""
    add_heading(doc, f"{number} Limitations", level=2)
    for t in items:
        doc.add_paragraph(t)


def small_sample_facts(diag_dir: Path) -> dict:
    """Small-sample selection experiment (diag_small_sample_selection.py, plus the post hoc age-only model)."""
    runs = pd.read_csv(diag_dir / "small_sample_selection_runs.csv")
    age = pd.read_csv(diag_dir / "small_sample_selection_age_only.csv")
    ix = ["n_train", "repeat"]
    age = age.set_index(ix)["AUROC"]
    names = {"LASSO (fitted on draw)": "LASSO", "Univariate AUROC (fitted on draw)": "Univariate AUROC",
             "Clinical prior (analyst)": "Clinical prior", "Random (mean of 5)": "Random"}
    by_k = {}
    for k, r in runs[runs["k"] < 48].groupby("k"):
        w = r.pivot(index=ix, columns="Method", values="AUROC")
        llm = w[[c for c in w.columns if c.startswith("LLM-Select")]]
        t = w[list(names)].rename(columns=names)
        t.insert(0, "Language models (mean of 4)", llm.mean(axis=1))
        t["Age only"] = age.reindex(t.index)
        assert t.notna().all().all(), "age-only and main runs use different draws"
        by_k[k] = t
    full = runs[runs["k"] == 48].pivot(index=ix, columns="Method", values="AUROC").rename(columns={
        "All 48, L2 logistic": "L2 logistic", "All 48, LASSO": "LASSO",
        "All 48, LASSO with LLM prior": "LASSO with LLM prior"})[["L2 logistic", "LASSO", "LASSO with LLM prior"]]
    n_full = int(runs["n_train"].max())
    sizes = [n for n in sorted(runs["n_train"].unique()) if n < n_full]

    def stat(d):      # paired differences: mean, 95% range across draws, share of draws above zero
        """Summarise paired differences per training size: mean, 95% range across draws, share above zero."""
        g = d.groupby(level="n_train")
        return pd.DataFrame({"mean": g.mean(), "lo": g.quantile(0.025), "hi": g.quantile(0.975),
                             "win": g.apply(lambda x: (x > 0).mean())}).loc[sizes]

    llm = "Language models (mean of 4)"
    diff = {(k, c): stat(t[llm] - t[c]) for k, t in by_k.items()
            for c in ["LASSO", "Univariate AUROC", "Clinical prior", "Age only"]}
    return {"by_k": by_k, "means10": by_k[10].groupby(level="n_train").mean(),
            "full48": full.groupby(level="n_train").mean(), "diff": diff,
            "hybrid": stat(full["LASSO with LLM prior"] - full["LASSO"]), "sizes": sizes, "n_full": n_full,
            "draws": int(runs[runs["n_train"] < n_full]["repeat"].nunique()),
            "cases": runs.drop_duplicates(ix).groupby("n_train")["cases"].mean()}


def small_sample_text(ss) -> str:
    """Short account of the small-sample selection result, shared by Paper 2 and the project report."""
    m10, dl, da, dc = (ss["means10"], ss["diff"][(10, "LASSO")], ss["diff"][(10, "Age only")],
                       ss["diff"][(10, "Clinical prior")])
    assert (dl.loc[50:250, "mean"] > 0).all() and (da.loc[50:250, "mean"] < 0).all() and da.loc[1000, "mean"] > 0
    assert (dc["mean"].abs() < 0.01).all()
    return (f"With few labelled rows, the language-model rankings were more reliable than LASSO. Over {ss['draws']} "
            f"training samples at each size, their top-10 AUROC was higher by {_rng(dl.loc[50:250, 'mean'], '{:.3f}')} "
            f"at 50 to 250 rows than that of a LASSO ranking fitted on the same rows. This is not specific to language "
            f"models, since an analyst's clinical prior did equally well (mean differences within "
            f"{dc['mean'].abs().max():.3f}). A multivariable model is also not worthwhile at those sizes. Age "
            f"alone, added as a post hoc comparison, reached {m10['Age only'].iloc[0]:.3f}, against "
            f"{_rng(m10.loc[50:250, 'Language models (mean of 4)'], '{:.3f}')} for the language-model rankings, which "
            f"passed it only from 1,000 rows.")


def critic_facts(diag_dir: Path) -> dict:
    """Structured-prompt experiment for the causal critique (diag_critic_structured.py)."""
    sm = pd.read_csv(diag_dir / "critic_structured_summary.csv")
    models = list(dict.fromkeys(sm["Model"]))
    orders = [a for a in dict.fromkeys(sm["Arm"]) if a.startswith("structured")]
    sm = sm.set_index(["Model", "Arm"])
    ans = pd.read_csv(diag_dir / "critic_structured_answers.csv")
    x = ans[ans["Arm"].isin(orders)]
    stable = (x.groupby(["Model", "Variable"])["Label"].nunique() == 1).groupby("Model").sum()
    chol = x[(x["Variable"] == "Total-Cholesterol") & (x["Label"] == "reverse_causation")].groupby("Model").size()
    better = {m: [a for a in orders if sm.loc[(m, a), "Change lo"] > 0] for m in models}
    ref = ans.drop_duplicates("Variable")["Reference"]
    return {"summary": sm, "models": models, "orders": orders, "stable": stable.reindex(models),
            "chol": chol.reindex(models).fillna(0).astype(int), "better": better,
            "improved": [m for m in models if "structured" in better[m]], "answers": ans, "n": len(ref),
            "n_rc": int((ref == "reverse_causation").sum()),
            "range": {m: (sm.loc[[(m, a) for a in orders], "Kappa"].min(), sm.loc[[(m, a) for a in orders], "Kappa"].max())
                      for m in models},
            "main": sm.xs("structured", level=1)["Kappa"],
            "ci": pd.read_csv(diag_dir / "critic_agreement_ci.csv", index_col="Model"),
            "rater2": _second_rater(diag_dir / "second_rater")}


def _second_rater(folder: Path):
    """Agreement table from the second, blinded rater (diag_critic_agreement.py), or None until the form is returned."""
    f = folder / "critic_second_rater_summary.csv"
    return pd.read_csv(f, index_col="Comparison") if f.exists() else None


EXT1, EXT2 = "Phi-4-mini-instruct", "Llama-3.1-8B-Instruct"     # claim extractors of Experiment D


def extractor_facts(diag_dir: Path, df_faith: pd.DataFrame) -> dict:
    """Second claim extractor (diag_second_extractor.py): both sets of scores, plus checks on every statement made."""
    import json
    sm = pd.read_csv(diag_dir / "second_extractor_summary.csv")
    own = sm[sm["Generator"].str.startswith("Self-scoring")]
    sm = sm[~sm["Generator"].str.startswith("Self-scoring")].set_index(["Condition", "Metric", "Generator"]).sort_index()
    gr = pd.read_csv(diag_dir / "second_extractor_grounding.csv").set_index(["Metric", "Extractor", "Generator"]).sort_index()
    ag = pd.read_csv(diag_dir / "second_extractor_agreement.csv")
    ctl = pd.read_csv(diag_dir / "second_extractor_control.csv").set_index("Extractor")
    pub = df_faith[df_faith["Condition"] != "reference"].set_index(["Condition", "Generator"]).sort_index()
    for m in ["Claim precision (top 5)", "Top-3 recall", "Unsupported claims"]:
        for c in ["grounded", "ungrounded"]:
            assert (sm.loc[(c, m), EXT1] - pub.loc[c, m]).abs().max() < 1e-3, \
                "table 15a and the second-extractor files disagree: rerun the pipeline, then diag_second_extractor.py"
    assert (gr.loc["Claim precision (top 5)", "Diff lo"] > 0).all() and (gr.loc["Top-3 recall", "Diff lo"] > 0).all()
    assert (gr.loc["Unsupported claims", "Diff hi"] < 0).all()
    assert ((own["Diff lo"] < 0) & (own["Diff hi"] > 0)).all()                       # no sign of self-favouring
    assert ctl.loc[EXT2, "Recall"] > 0.9 > ctl.loc[EXT1, "Recall"] and (ctl["Precision"] == 1).all()
    assert (sm.loc[("grounded", "Unsupported claims"), "Diff hi"] < 0).all()
    known = set(pd.read_csv(TAB / "13b_feature_rankings_all.csv").iloc[:, 0])
    cl = pd.read_csv(diag_dir / "second_extractor_claims.csv")
    cl = cl[cl["Condition"] == "grounded"]
    bad = {e: np.mean([c.get("variable") not in known for j in x["Claims"] for c in json.loads(j)])
           for e, x in cl.groupby("Extractor")}
    names = list(pub.loc["grounded"].index)
    f = lambda c, m, g, e: f"{sm.loc[(c, m, g), e]:.2f}"
    table = pd.DataFrame([{"Model": g, "Condition": c, **{f"{short}, {en}": f(c, m, g, e)
                           for m, short in [("Claim precision (top 5)", "Precision (top 5)"), ("Top-3 recall", "Top-3 recall"),
                                            ("Unsupported claims", "Unsupported")]
                           for e, en in [(EXT1, "Phi-4-mini"), (EXT2, "Llama-3.1-8B")]}}
                          for g in names for c in ["grounded", "ungrounded"]])
    table.attrs["font"] = 7.5
    return {"rng": lambda c, m, e: _rng(sm.loc[(c, m), e]), "gain": gr.loc[("Claim precision (top 5)", EXT2)],
            "control": ctl, "bad_name": bad, "same_dir": ag["Same direction"], "overlap": ag["Variable overlap (Jaccard)"],
            "table": table}


def extractor_text(ex: dict) -> str:
    """Result of the second extractor, shared by Paper 2 and the project report."""
    c, g = ex["control"], ex["gain"]
    r = ex["rng"]
    return (f"To test whether these scores depend on the extractor, {EXT2}, which is not one of the evaluated models, "
            f"read the same explanations with the same prompt. On the template explanations, whose claims are known, it "
            f"recovered {c.loc[EXT2, 'Recall']:.0%} of the claims, against {c.loc[EXT1, 'Recall']:.0%} for {EXT1}, and every "
            f"valid claim that either extractor returned was correct. The second extractor confirmed the effect of "
            f"grounding. Precision was higher with SHAP values for every model, by {_rng(g['Difference'])}, and every 95% "
            f"interval excluded zero. It also gave higher coverage for grounded explanations (top-3 recall "
            f"{r('grounded', 'Top-3 recall', EXT2)}) and fewer unsupported claims "
            f"({r('grounded', 'Unsupported claims', EXT2)}). Part of that gap comes from naming errors and does not "
            f"represent false claims. Of the claims {EXT1} extracted from grounded explanations, "
            f"{ex['bad_name'][EXT1]:.0%} used a name outside the requested list, against {ex['bad_name'][EXT2]:.0%} for "
            f"{EXT2}, and such claims count as unsupported. Where both extractors found the same variable they gave the "
            f"same direction in {_rng(ex['same_dir'], '{:.0%}')} of cases. We found no sign that {EXT1} favoured its own "
            f"explanations, as the interval for a self-scoring advantage included zero for every metric.")


def critic_ci_table(df_agg: pd.DataFrame, ci: pd.DataFrame) -> pd.DataFrame:
    """Table 14c with 95% bootstrap intervals over the 21 associations (diag_critic_agreement.py)."""
    agg = _ix(df_agg)
    assert (ci.loc[agg.index, "Kappa"] - agg[KAPPA_COL]).abs().max() < 1e-9, "CI file is stale: rerun diag_critic_agreement.py"
    return pd.DataFrame({"Model": agg.index,
                         "Cohen's kappa (95% CI)": [f"{r.Kappa:.2f} ({r['Kappa lo']:.2f} to {r['Kappa hi']:.2f})" for _, r in ci.loc[agg.index].iterrows()],
                         "Agreement (95% CI)": [f"{r.Agreement:.2f} ({r['Agreement lo']:.2f} to {r['Agreement hi']:.2f})" for _, r in ci.loc[agg.index].iterrows()],
                         "Cholesterol labelled reverse causation": ["Yes" if v else "No" for v in agg.iloc[:, -1].astype(str).eq("True")]})


def critic_ci_text(ci: pd.DataFrame) -> str:
    """Sentence on how wide the kappa intervals are; asserts the facts it states."""
    above = ci.index[ci["Kappa lo"] > 0].tolist()
    flat = ci.index[(ci["Kappa lo"] == 0) & (ci["Kappa hi"] == 0)].tolist()
    assert above == ["Phi-4-mini-instruct"] and len(flat) == 2 and (ci["Kappa hi"] < 0.6).all()
    lo, hi = ci.loc[above[0], ["Kappa lo", "Kappa hi"]]
    return (f"With 21 associations the intervals are wide. Only {above[0]} had an interval above zero ({lo:.2f} to "
            f"{hi:.2f}), and no upper limit reached 0.6. The intervals for {flat[0]} and {flat[1]} are a single point "
            f"because these models gave the same label to every association they parsed, and kappa is then zero in "
            f"every resample.")


def critic_text(cs) -> str:
    """Short account of the structured-prompt experiment, shared by Paper 2 and the project report."""
    sm, n_ord = cs["summary"], len(cs["orders"])
    robust = [m for m in cs["improved"] if len(cs["better"][m]) == n_ord]
    assert len(cs["improved"]) == 2 and robust == ["MedGemma-4B-IT"]      # wording below depends on this
    other = next(m for m in cs["improved"] if m not in robust)
    ch = lambda m: (f"{m} ({sm.loc[(m, 'structured'), 'Change']:+.2f}, 95% CI "
                    f"{sm.loc[(m, 'structured'), 'Change lo']:+.2f} to {sm.loc[(m, 'structured'), 'Change hi']:+.2f})")
    return (f"To test whether the prompt was to blame, we reran the critique with a structured prompt fixed in advance. It "
            f"contained category definitions, worked examples from other diseases, and reasoning before the label. Kappa "
            f"became {_rng(cs['main'])}. The interval for the change excluded zero for {ch(robust[0])} and {ch(other)}, but "
            f"not for the other two models. Listing the same categories in {n_ord} different orders showed how fragile this "
            f"is. The gain held in every order only for {robust[0]}, which had started below chance, and in "
            f"{len(cs['better'][other])} of {n_ord} orders for {other}. Each model gave the same label in all orders for only "
            f"{cs['stable'].min()} to {cs['stable'].max()} of {cs['n']} associations. The prompt was written with knowledge of "
            f"the reference labels, which come from one analyst.")


P1_TITLE = ("Resampling Before the Train-Test Split Inflates Coronary Heart Disease Detection in NHANES: "
            "A Leakage Audit, Calibration, and Reverse-Causation Study")

# Reference list of Paper 1. Details were checked against PubMed or Crossref; the arXiv text of [dutta] was read for the
# cohort numbers quoted in the paper.
P1_REFS = {
    "nhanes": "Centers for Disease Control and Prevention, National Center for Health Statistics. National Health and "
              "Nutrition Examination Survey. https://www.cdc.gov/nchs/nhanes/",
    "kapoor": "Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. "
              "Patterns. 2023;4(9):100804. doi:10.1016/j.patter.2023.100804",
    "iacobescu": "Iacobescu P, Marina V, Anghel C, Anghele AD. Evaluating binary classifiers for cardiovascular disease "
                 "prediction: enhancing early diagnostic capabilities. J Cardiovasc Dev Dis. 2024;11(12):396. "
                 "doi:10.3390/jcdd11120396",
    "eltawil": "Eltawil M, Byham-Gray L, Jia Y, Mistry N, Parrott J, Gohel S. Comment on Iacobescu et al. Evaluating "
               "binary classifiers for cardiovascular disease prediction: enhancing early diagnostic capabilities. "
               "J Cardiovasc Dev Dis. 2026;13(1):46. doi:10.3390/jcdd13010046",
    "reply": "Iacobescu P, Marina V, Anghel C, Anghele AD. Reply to Eltawil et al. J Cardiovasc Dev Dis. "
             "2026;13(1):47. doi:10.3390/jcdd13010047",
    "muniasamy": "Muniasamy A, Begum A, Sabahath A, Yaqub H, Karunakaran G. Coronary heart disease classification using "
                 "deep learning approach with feature selection for improved accuracy. Technol Health Care. "
                 "2024;32(3):1991-2007. doi:10.3233/THC-231807",
    "dutta": "Dutta A, Batabyal T, Basu M, Acton ST. An efficient convolutional neural network for coronary heart "
             "disease prediction. Expert Syst Appl. 2020;159:113408. doi:10.1016/j.eswa.2020.113408",
    "gedik": "Gedik N. Leakage-free evaluation of heart disease prediction models under nested cross-validation: "
             "discrimination, calibration, and decision-curve analysis. Sci Rep. 2026. "
             "doi:10.1038/s41598-026-56565-8",
    "li": "Li K, Zeng G, Zhang Z, et al. Machine learning and SHAP interpretation for predicting coronary heart "
          "disease-diabetes comorbidity with dietary antioxidants. Sci Rep. 2026;16(1). "
          "doi:10.1038/s41598-026-51080-2",
    "islam": "Islam J, Datta D, Akhter F. Leakage-safe precision-aware dual-branch FT-Transformer for population-scale "
             "heart disease risk prediction. Sensors. 2026;26(11):3417. doi:10.3390/s26113417",
    "goorbergh": "van den Goorbergh R, van Smeden M, Timmerman D, Van Calster B. The harm of class imbalance corrections "
                 "for risk prediction models: illustration and simulation using logistic regression. J Am Med Inform "
                 "Assoc. 2022;29(9):1525-1534. doi:10.1093/jamia/ocac093",
    "mani": "Mani I, Zhang I. kNN approach to unbalanced data distributions: a case study involving information "
            "extraction. In: Proceedings of the ICML Workshop on Learning from Imbalanced Datasets; 2003.",
    "smote": "Chawla NV, Bowyer KW, Hall LO, Kegelmeyer WP. SMOTE: synthetic minority over-sampling technique. J Artif "
             "Intell Res. 2002;16:321-357. doi:10.1613/jair.953",
    "xgboost": "Chen T, Guestrin C. XGBoost: a scalable tree boosting system. In: Proceedings of the 22nd ACM SIGKDD "
               "International Conference on Knowledge Discovery and Data Mining; 2016:785-794. "
               "doi:10.1145/2939672.2939785",
    "calster": "Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of "
               "predictive analytics. BMC Med. 2019;17(1):230. doi:10.1186/s12916-019-1466-7",
    "vickers": "Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med "
               "Decis Making. 2006;26(6):565-574. doi:10.1177/0272989X06295361",
}


class Citations:
    """Numbers references in order of first use; cite('a', 'b') returns '[1,2]' and write() adds the list."""

    def __init__(self, refs: dict):
        """refs: key -> formatted reference."""
        self.refs, self.order = refs, []

    def __call__(self, *keys: str) -> str:
        """In-text marker for one or more references."""
        for k in keys:
            if k not in self.order:
                assert k in self.refs, f"unknown reference {k}"
                self.order.append(k)
        return "[" + ",".join(str(n) for n in sorted(self.order.index(k) + 1 for k in keys)) + "]"

    def write(self, doc: Document) -> None:
        """Reference list; every listed reference must be cited."""
        assert set(self.order) == set(self.refs), f"uncited: {set(self.refs) - set(self.order)}"
        add_heading(doc, "References", level=1)
        for n, k in enumerate(self.order, 1):
            doc.add_paragraph(f"{n}. {self.refs[k]}")


def build_paper1(df_bench, df_proto, df_imb, df_sub, df_temp, summary, df_assoc, df_port, df_ref) -> Path:
    """Build Paper 1: Leakage-Free Classical ML Benchmark (FL & Hardware as future work)."""
    of = outcome_facts()
    doc = init_doc(
        P1_TITLE,
        "Paper 1: Classical Machine Learning Baseline and Methodological Audit (v7)"
    )
    add_abstract(
        doc,
        "Some machine learning studies of heart disease report accuracy near 99%. Balancing the classes before the "
        "train-test split can produce such figures without a better model. We measure this effect for coronary heart "
        "disease (CHD) in a national survey, using 37,079 adult participants (1,508 CHD cases, 4.07% prevalence) from nine "
        "NHANES survey cycles (1999 to 2016) and 48 routine predictors. We first audit pre-split NearMiss-2 resampling "
        "and then establish a strict leakage-free 5-fold cross-validation benchmark. Pre-split NearMiss-2 distorts "
        "feature-outcome correlations (e.g., GGT shifts from r = +0.015 to -0.505) and creates apparent "
        "discrimination that is lost under natural prevalence. Under leakage-free evaluation, XGBoost "
        "(AUROC 0.875, 95% CI 0.867 to 0.882) and L2 Logistic Regression (AUROC 0.870, 95% CI 0.861 to 0.878) "
        "discriminate almost equally well, and L2 Logistic Regression is better calibrated "
        "(calibration slope 0.975, calibration-in-the-large -0.002). Age-adjusted association analysis shows "
        "strong reverse-causation signatures, in which lower total cholesterol, pulse, and systolic blood pressure are "
        "associated with prevalent CHD, consistent with treatment after diagnosis. "
        f"These findings held when self-reported heart attack and angina were added to the outcome ({of['broad']['cases']:,} "
        "cases). Privacy-preserving federated learning across multi-site clinical cohorts and embedded hardware "
        "acceleration of the portable linear models are planned as the next phases of this work.",
        "Coronary Heart Disease, NHANES, Data Leakage, NearMiss-2, Calibration, Reverse Causation, Temporal Validation"
    )

    cite = Citations(P1_REFS)
    add_heading(doc, "1. Introduction", level=1)
    doc.add_paragraph(
        "Preventive cardiology depends on accurate risk stratification for coronary heart disease (CHD) from routine clinical "
        "and laboratory measurements. CHD is uncommon in population surveys, so studies often "
        f"balance the classes by undersampling, for example with NearMiss {cite('mani')}, or by oversampling, for example "
        f"with SMOTE {cite('smote')}. When this is done on the whole dataset before the train-test split, the test data are "
        "no longer a sample of the population and may share information with the training data. This paper measures the "
        "size of that effect in the National Health and Nutrition Examination Survey (NHANES) "
        f"{cite('nhanes')}. It also sets a benchmark for seven model families without leakage and examines their "
        "calibration, clinical utility, subgroup performance, reverse causation and stability over later survey cycles."
    )
    proto = _ix(df_proto)
    add_heading(doc, "1.1 Related work", level=2)
    doc.add_paragraph(
        f"Leakage is a known problem in machine learning, and one review found it in 17 fields, affecting 294 papers "
        f"{cite('kapoor')}. In heart disease, a study of survey data from the Centers for Disease Control and Prevention "
        f"reported 99% accuracy with k-nearest neighbors {cite('iacobescu')}. A later comment reported that the classes had "
        f"been balanced before the split and that accuracy fell to about 80% once this was corrected {cite('eltawil')}. The "
        f"authors have replied {cite('reply')}. Imbalance corrections have also been shown to harm calibration "
        f"without improving discrimination {cite('goorbergh')}."
    )
    doc.add_paragraph(
        f"Two earlier studies classified CHD in NHANES with convolutional neural networks. Dutta et al. used the same "
        f"survey cycles and number of participants as this study and reported a balanced accuracy of 79.5% on imbalanced "
        f"test data {cite('dutta')}, while Muniasamy et al. reported an accuracy of 99.36% {cite('muniasamy')}. Leakage-free "
        f"designs have been adopted in more recent work, including nested cross-validation with calibration and decision "
        f"curves in 920 patients of the UCI heart disease cohorts {cite('gedik')}, SMOTE inside each fold for CHD with "
        f"diabetes in NHANES {cite('li')}, and training-fold-only tuning in a large telephone survey with a further "
        f"evaluation on NHANES {cite('islam')}."
    )
    doc.add_paragraph(
        "A leakage-free evaluation is therefore not new in itself, and the contribution of this study lies in three "
        "additions. The inflation is measured directly, by running the flawed and the corrected protocol on the same "
        f"participants (area under the receiver operating characteristic curve, AUROC, {proto.iloc[0]['AUROC']:.3f} and {proto.iloc[1]['AUROC']:.3f}) and identifying which predictors "
        "the resampling distorts. Calibration, clinical utility and temporal validation are reported at the natural "
        "prevalence of a national survey. Finally, several associations with CHD are shown to run opposite to the known "
        "causal direction, which limits what models trained on prevalent disease can be used for."
    )

    add_heading(doc, "2. Cohort and Leakage-Free Experimental Protocol", level=1)
    doc.add_paragraph(
        "The study cohort comprises 37,079 adult NHANES participants from nine survey cycles, 1999 to 2016 (1,508 self-reported CHD cases; 4.07% "
        "prevalence) with 48 predictors (40 numeric laboratory/anthropometric variables and 8 categorical "
        "demographic/behavioral variables). A participant is a case if they answered yes to NHANES item MCQ160C, which asks "
        "adults aged 20 years or older whether a doctor or other health professional has ever told them that they had "
        "coronary heart disease. We matched the study file to the public CDC questionnaire and demographic files on the "
        f"participant identifier (SEQN), and the CHD label, age and sex agreed for all {int(of['lab']['participants']):,} "
        f"participants. Dutta et al. {cite('dutta')} reported 1,300 CHD cases among the same number of participants; the "
        "file analyzed here records 1,508, the number given by the CDC files for these participants, and we could not "
        "determine the source of the difference. SEQN is strictly excluded from modeling."
    )
    doc.add_paragraph(
        "Right-skewed numeric predictors receive log-transformation inside linear-model pipelines only. All "
        "imputation, scaling, and encoding steps are fit strictly within each training fold of 5-fold stratified "
        "cross-validation (seed = 2095), and confidence intervals use 1,000 bootstrap replicates. The model families include "
        f"XGBoost {cite('xgboost')}. Calibration is reported as slope and calibration-in-the-large {cite('calster')}, and "
        f"clinical utility as net benefit in decision curves {cite('vickers')}. In a sensitivity analysis we repeated the "
        "leakage audit, benchmark, association analysis and temporal validation with two other outcome definitions. The "
        "broader definition also counts self-reported heart attack or angina as a case. The stricter one keeps the "
        "original cases and removes controls who reported either condition. A second sensitivity analysis applied the NHANES "
        "examination weights with the survey strata and primary sampling units, following the CDC guidance for combining "
        f"cycles {cite('nhanes')}. Intervals for that analysis come from a bootstrap that resamples sampling units within "
        "strata (500 draws), and the odds ratios use standard errors clustered on sampling units. Figure 1 shows the study design."
    )
    add_native_figure(doc, lambda: F.design_p1(summary),
                      "Study design: cohort, leakage audit, leakage-free cross-validation, model families and evaluation.")

    add_heading(doc, "3. Resampling Leakage Audit and Classical Benchmark Results", level=1)
    bench = _ix(df_bench)
    o, nm_, none_, allneg = (proto.iloc[i] for i in range(4))
    assert none_["Recall"] == 0 and none_["Accuracy"] == allneg["Accuracy"]
    doc.add_paragraph(
        f"When NearMiss-2 was applied to the whole dataset before the split, a random forest reached an accuracy of "
        f"{o['Accuracy']:.3f} and an AUROC of {o['AUROC']:.3f} (Table 1). Confining the same resampling to the training data "
        f"and testing at natural prevalence lowered the AUROC to {nm_['AUROC']:.3f} and the precision to "
        f"{nm_['Precision']:.3f}. Without any resampling the AUROC was {none_['AUROC']:.3f}. No participant with CHD crossed "
        f"the 0.5 threshold in that model, so its accuracy of {none_['Accuracy']:.3f} equals that of predicting no CHD for "
        f"everyone."
    )
    var = summary["nearmiss_most_distorted"]["variable"]
    name = {"GGT": "gamma-glutamyl transferase (GGT)"}[var]
    med = pd.read_csv(TAB / "02_nearmiss_most_distorted.csv").set_index("Group")["50%"]
    cor = pd.read_csv(OUT_V7 / "figure_data" / "fig02b_nearmiss_correlations.csv").set_index("Variable").loc[var]
    doc.add_paragraph(
        f"The resampling also changed which controls the model saw (Figure 2). Among the controls that NearMiss-2 kept, the "
        f"median {name} was {med['NearMiss-2 controls']:.0f}, compared with {med['All controls']:.0f} in all controls and "
        f"{med['Cases']:.0f} in cases. The correlation of {var} with CHD shifted from r = {cor['Full data']:+.3f} to "
        f"{cor['After NearMiss-2']:+.3f}, which made a nearly uninformative enzyme look like a strong predictor."
    )
    add_df_table(doc, df_proto, "Table 1. Protocol Comparison: Pre-Split Resampling Leakage vs. Leakage-Free Evaluation.")
    add_native_figure(doc, lambda: F.fig_nearmiss(summary), "Distortion induced by pre-split NearMiss-2 undersampling: (A) the controls it keeps, (B) predictor-CHD correlations before and after resampling.")
    xgb_, lr_, age_ = (bench.loc[m] for m in ("XGBoost", "Logistic regression (L2)", "Age only (logistic)"))
    multi = bench.drop(index="Age only (logistic)")["AUROC"]
    dca = pd.read_csv(OUT_V7 / "figure_data" / "fig06b_dca.csv").query("0.02 <= Threshold <= 0.30")
    assert all((dca[m] > dca[["Treat all", "Treat none"]].max(axis=1)).all() for m in ("XGBoost", "Logistic regression (L2)"))
    doc.add_paragraph(
        f"In leakage-free cross-validation, the AUROC of the multivariable models lay between {multi.min():.3f} and "
        f"{multi.max():.3f} (Table 2, Figure 3), while age alone reached {age_['AUROC']:.3f}. XGBoost had the highest AUROC "
        f"({xgb_['AUROC']:.3f}, 95% CI {xgb_['AUROC 95% CI'].replace('-', ' to ')}), followed closely by L2 logistic regression "
        f"({lr_['AUROC']:.3f}, 95% CI {lr_['AUROC 95% CI'].replace('-', ' to ')}). Logistic regression was better calibrated than "
        f"XGBoost, with a calibration slope of {lr_['Calibration slope']:.3f} against {xgb_['Calibration slope']:.3f} and "
        f"calibration-in-the-large of {lr_['Calibration-in-the-large']:+.3f} against {xgb_['Calibration-in-the-large']:+.3f}. "
        f"Between risk thresholds of 0.02 and 0.30, both models gave a higher net benefit than treating everyone or no one "
        f"(Figure 4). The linear models were exported in portable form (C header and JSON), and the exports reproduce the "
        f"pipeline to within {df_port['Max |difference|, float64'].max():.1e} in double precision."
    )
    add_df_table(doc, df_bench, "Table 2. Leakage-Free 5-Fold Cross-Validation Benchmark Leaderboard (n = 37,079).")
    add_native_figure(doc, F.fig_roc_pr, "Out-of-fold ROC (A) and precision-recall (B) curves of the leakage-free classical classifiers; legend values are AUROC and AUPRC.")
    add_native_figure(doc, F.fig_calibration_dca, "Calibration by deciles of predicted risk (A) and decision curves (B).")

    add_heading(doc, "4. Subgroup Fairness, Reverse Causation, and Temporal Validation", level=1)
    tl_ = _ix(df_temp).loc["Logistic regression (L2)"]
    assert tl_["Calibration-in-the-large"] < 0
    xs = df_sub[df_sub["Model"] == "XGBoost"].set_index(["Grouping", "Subgroup"])["AUROC"]
    assert xs["Age"].max() < xs["Sex"].min() and xs[("Diabetes", "yes")] < xs[("Diabetes", "no")]
    doc.add_paragraph(
        f"Discrimination was similar in men and women (XGBoost AUROC {xs[('Sex', 'male')]:.3f} and "
        f"{xs[('Sex', 'female')]:.3f}). It was lower within age bands ({_rng(xs['Age'], '{:.3f}')}) and in participants with "
        f"diabetes ({xs[('Diabetes', 'yes')]:.3f}, against {xs[('Diabetes', 'no')]:.3f} without), groups in which age "
        "varies less and so separates cases from controls less well (Table 3)."
    )
    doc.add_paragraph(
        "Age-adjusted logistic regression shows pronounced reverse-causation signatures. Lower "
        "total cholesterol, lower systolic blood pressure, and lower resting pulse are associated "
        "with prevalent CHD (Figure 5), a pattern consistent with diagnosed patients receiving statins, antihypertensives, and "
        "beta-blockers. Medication use was not among the study variables, so this could not be tested directly. "
        "When models were trained on earlier NHANES cycles and tested on held-out later cycles, discrimination remained "
        f"stable (Table 4, Figure 6). Logistic regression had an AUROC of {tl_['AUROC']:.3f} and a calibration slope of "
        f"{tl_['Calibration slope']:.3f} on the later cycles. Its calibration-in-the-large was "
        f"{tl_['Calibration-in-the-large']:.3f}, so predicted risks were on average too high there."
    )
    ag = pd.read_csv(TAB.parent / "diagnostics" / "age_by_subgroup.csv").set_index(["Grouping", "Subgroup"])
    key = pd.MultiIndex.from_frame(df_sub[["Grouping", "Subgroup"]])
    ags = ag.reindex(key)
    assert (ags["n"].values == df_sub["n"].values).all() and (ags["Cases"].values == df_sub["Cases"].values).all()
    al = ag.loc[("All", "all")]
    assert all(ag.loc[k, "Age SD"] < al["Age SD"] and ag.loc[k, "Age-only AUROC"] < al["Age-only AUROC"]
               for k in [("Age", "<45"), ("Age", "45-64"), ("Age", ">=65"), ("Diabetes", "yes")])
    stab = pd.DataFrame({
        "Model": df_sub["Model"], "Grouping": df_sub["Grouping"], "Subgroup": df_sub["Subgroup"],
        "n": df_sub["n"].map("{:,}".format),
        "Cases (%)": [f"{c:,} ({q:.1%})" for c, q in zip(df_sub["Cases"], df_sub["Prevalence"])],
        "Age SD (years)": [f"{v:.1f}" for v in ags["Age SD"]], "AUROC, age alone": ags["Age-only AUROC"].values,
        "AUROC, model (95% CI)": [f"{a:.3f} ({l:.3f} to {h:.3f})" for a, l, h in
                                  zip(df_sub["AUROC"], df_sub["AUROC lo"], df_sub["AUROC hi"])],
        "AUPRC": df_sub["AUPRC"], "O/E": [f"{v:.2f}" for v in df_sub["O/E"]]})
    add_df_table(doc, stab, "Subgroup discrimination and calibration, with the spread of age and the AUROC of age alone in "
                            f"each subgroup. In all participants the age SD is {al['Age SD']:.1f} years and age alone "
                            f"reaches AUROC {al['Age-only AUROC']:.3f}. O/E: observed over expected cases.")
    add_native_figure(doc, F.fig_associations, "Age-adjusted odds ratios with 95% CIs (A; blue: below 1, red: above 1, grey: includes 1) and median (IQR) cholesterol (B) and pulse (C) by age band and CHD status, showing post-diagnosis reverse-causation signatures.")
    add_df_table(doc, df_temp, "Table 4. Temporal Validation Across Held-Out NHANES Survey Cycles.")
    add_native_figure(doc, F.fig_temporal, "Temporal validation: CHD prevalence by survey cycle (A; blue: training cycles, orange: test cycles) and calibration on the later cycles (B).")

    add_heading(doc, "4.1 Sensitivity to the outcome definition", level=2)
    b, st, ch = of["broad"], of["strict"], of["chd"]
    orc = lambda v, k: (f"{of['assoc'].loc[(v, 'per SD'), f'OR {k}']:.2f}, 95% CI {of['assoc'].loc[(v, 'per SD'), f'Lower {k}']:.2f} "
                        f"to {of['assoc'].loc[(v, 'per SD'), f'Upper {k}']:.2f}")
    t_out = doc._chd.n_tab + 1
    doc.add_paragraph(
        f"Adding self-reported heart attack and angina to the outcome raised the number of cases from {ch['cases']:,} to "
        f"{b['cases']:,}, and the main findings held (Table {t_out}). Discrimination was slightly lower, with an AUROC of "
        f"{b['xgb']['AUROC']:.3f} for XGBoost and {b['lr']['AUROC']:.3f} for logistic regression, and the calibration slope of "
        f"logistic regression again lay closer to 1. Total cholesterol remained inversely associated with the outcome "
        f"(OR per SD {orc('Total-Cholesterol', 'broad')}), as did systolic blood pressure ({orc('Systolic', 'broad')}) and "
        f"resting pulse ({orc('X60-sec-pulse', 'broad')}), although all three associations were weaker than in the main "
        f"analysis."
    )
    assert all(of["assoc"].loc[(v, "per SD"), "OR broad"] > of["assoc"].loc[(v, "per SD"), "OR chd"]
               for v in ("Total-Cholesterol", "Systolic", "X60-sec-pulse"))
    assert b["xgb"]["AUROC"] < ch["xgb"]["AUROC"] < st["xgb"]["AUROC"] and st["fixed"] < 0.5
    doc.add_paragraph(
        f"Removing the {ch['n'] - st['n']:,} controls who reported either condition had the opposite effect on "
        f"discrimination, which rose to {st['xgb']['AUROC']:.3f} for XGBoost and {st['lr']['AUROC']:.3f} for logistic "
        f"regression. Pre-split resampling inflated performance under every definition. The AUROC fell from "
        f"{b['leaky']:.3f} to {b['fixed']:.3f} with the broader outcome once NearMiss-2 was confined to the training data, "
        f"and from {st['leaky']:.3f} to {st['fixed']:.3f}, below chance, with the stricter controls."
    )
    otab = outcome_table(of)
    add_df_table(doc, otab, "Sensitivity of the main results to the outcome definition. The two resampling columns refer to "
                            "the random forest of Table 1 and do not depend on the model named in the row.")

    add_heading(doc, "4.2 Sensitivity to the survey weights", level=2)
    wf = weights_facts()
    wm, wp, wa = wf["models"], wf["prev"], wf["assoc"]
    lw, xw = wm.loc[("Logistic regression (L2)", "weighted")], wm.loc[("XGBoost", "weighted")]
    aw = wm.loc[("Age only (logistic)", "weighted")]
    assert xw["AUROC"] > lw["AUROC"] > aw["AUROC"] and lw["Calibration-in-the-large lower"] < 0 < xw["Calibration-in-the-large lower"]
    assert abs(xw["Calibration slope"] - 1) < abs(lw["Calibration slope"] - 1)          # stated as a change below
    orw = lambda v: f"{wa.loc[v, 'OR weighted']:.2f}, 95% CI {wa.loc[v, 'Lower weighted']:.2f} to {wa.loc[v, 'Upper weighted']:.2f}"
    doc.add_paragraph(
        f"With the survey weights, the estimated prevalence of CHD was {wp.loc['weighted', 'Prevalence']:.2%} (95% CI "
        f"{wp.loc['weighted', 'Lower']:.2%} to {wp.loc['weighted', 'Upper']:.2%}), against {wp.loc['unweighted', 'Prevalence']:.2%} "
        f"in the unweighted sample. Discrimination was slightly higher with the weights (Table {doc._chd.n_tab + 1}). The AUROC "
        f"was {xw['AUROC']:.3f} for XGBoost, {lw['AUROC']:.3f} for logistic regression and {aw['AUROC']:.3f} for age alone, so "
        f"the ranking of the models did not change.")
    doc.add_paragraph(
        f"Calibration changed more. The calibration slope of logistic regression rose to {lw['Calibration slope']:.3f}, "
        f"while that of XGBoost was {xw['Calibration slope']:.3f}, closer to 1. Calibration-in-the-large was "
        f"{lw['Calibration-in-the-large']:+.3f} for logistic regression, with an interval that includes zero, and "
        f"{xw['Calibration-in-the-large']:+.3f} for XGBoost (95% CI {xw['Calibration-in-the-large lower']:+.3f} to "
        f"{xw['Calibration-in-the-large upper']:+.3f}), which means that XGBoost underestimated risk in the weighted "
        f"population. The inverse associations remained for total cholesterol (OR per SD {orw('Total-Cholesterol')}), "
        f"systolic blood pressure ({orw('Systolic')}) and resting pulse ({orw('X60-sec-pulse')}).")
    add_df_table(doc, weights_table(wf), "Out-of-fold discrimination and calibration without and with the NHANES "
                 "examination weights. Intervals for the weighted estimates come from 500 bootstrap draws of sampling units "
                 "within strata.")

    add_heading(doc, "5. Planned Next-Phase Extensions (Future Work)", level=1)
    doc.add_paragraph(
        "The empirical scope of this manuscript is limited to centralized, leakage-free methodological benchmarking on "
        "NHANES. Two extensions are planned for subsequent phases and are not yet implemented in this study. The first is "
        "Federated Learning, which would extend the calibrated classical models to privacy-preserving multi-institutional "
        "training across distributed hospital and survey nodes without raw patient data exchange. The second is Embedded "
        "Hardware Implementation, in which the lightweight linear models, whose portable C/JSON mathematical "
        "specifications are verified here, would be synthesized and benchmarked on resource-constrained "
        "edge/FPGA/microcontroller targets for point-of-care screening."
    )

    add_limitations(doc, "5.1", shared_limits())
    cite.write(doc)
    check_pointers(doc, {"Table 1": "Protocol", "Table 2": "Benchmark", "Table 3": "Subgroup", "Table 4": "Temporal",
                         "Figure 1": "Study design", "Figure 2": "NearMiss-2", "Figure 3": "ROC", "Figure 4": "decision curves",
                         "Figure 5": "odds ratios", "Figure 6": "Temporal",
                         "Table 5": "outcome definition", "Table 6": "examination weights"})
    return finish(doc, DOC_OUT / "Paper1_CHD_LeakageFree_v7.docx",
                  overview_p1(summary, df_proto, df_bench, df_temp, df_assoc, df_port, df_ref))


PROMPT_TOKENS_K32 = 19100   # Llama-3.2 tokenizer: 32-shot yes/no prompt incl. system text = 19,103-19,114 tokens


def inversion_facts(df_pred: pd.DataFrame, df_drv: pd.DataFrame) -> dict:
    """Numbers for the few-shot P(Yes) inversion, read from tables 12b and 12d (no hard-coded results)."""
    yn = df_pred[df_pred["Mode"] == "yes_no"]
    inv = yn[yn["AUROC"] < 0.5]
    model = inv["Model"].mode().iat[0]
    m_pred = yn[yn["Model"] == model].set_index("Shots")
    drv = df_drv[(df_drv["Model"] == model) & (df_drv["Mode"] == "yes_no")].set_index("Shots")
    verb = df_drv[(df_drv["Model"] == model) & (df_drv["Mode"] == "verbalized")]
    others = df_drv[df_drv["Model"] != model]
    shots = sorted(inv[inv["Model"] == model]["Shots"])
    # Text states that few-shot never beats the best zero-shot result for any model: check it.
    best0 = df_pred[df_pred["Shots"] == 0].groupby("Model")["AUROC"].max()
    bestk = df_pred[df_pred["Shots"] > 0].groupby("Model")["AUROC"].max()
    assert (bestk <= best0).all(), f"few-shot beats zero-shot for {list(bestk[bestk > best0].index)}: revise the text"
    return {
        "model": model,
        "shots": shots,
        "auc": {k: m_pred.loc[k, "AUROC"] for k in m_pred.index},
        "ci": {k: m_pred.loc[k, "AUROC 95% CI"] for k in m_pred.index},
        "age": {k: drv.loc[k, "rho (Age)"] for k in drv.index},
        "label": {k: drv.loc[k, "rho (label)"] for k in drv.index},
        "verb_min_label": verb["rho (label)"].min(),
        "verb_max_label": verb["rho (label)"].max(),
        "others_min_age": others["rho (Age)"].min(),
        "other_models_ok": bool((others["rho (label)"] > 0).all()),
    }


def mass_facts(diag_dir: Path, model: str) -> dict:
    """Numbers from the Yes/No probability-mass diagnostic (Implementation/diag_yesno_mass.py)."""
    import json
    from collections import Counter
    from scipy.stats import spearmanr
    summ = pd.read_csv(diag_dir / "yesno_mass_summary.csv")
    per = pd.read_csv(diag_dir / "yesno_mass_per_prompt.csv")
    top5 = pd.read_csv(diag_dir / "yesno_top5_tokens.csv")
    m = summ[summ["Model"] == model].set_index("Shots")
    others = summ[summ["Model"] != model]
    rank = {(mm, k): spearmanr(x["ratio"], x["ratio_cached"])[0] for (mm, k), x in per.groupby(["Model", "Shots"])}
    leftover = Counter()
    for s in top5[top5["Model"] == model]["top5"]:
        for tok, p in json.loads(s):
            if tok.strip().lower() not in ("yes", "no"):
                leftover[tok.strip()] += p
    return {
        "n": int(m["n"].iloc[0]), "shots": list(m.index), "mass": m["mass median"], "mass_min": m["mass min"].min(),
        "mass_max": m["mass max"].max(), "top_yesno_min": m["top1 is Yes/No"].min(), "auc": m["AUROC (ratio)"],
        "age": m["rho ratio~Age"], "other_model": others["Model"].iat[0] if len(others) else None,
        "other_mass_lo": others["mass median"].min(), "other_mass_hi": others["mass median"].max(),
        "rank_min": min(v for (mm, _), v in rank.items() if mm == model),
        "rank_max": max(v for (mm, _), v in rank.items() if mm == model),
        "leftover_token": leftover.most_common(1)[0][0] if leftover else None,
        "table": summ[["Model", "Shots", "n", "prompt tokens", "mass median", "mass min", "mass max",
                       "top1 is Yes/No", "AUROC (ratio)", "rho ratio~Age"]].astype(
            {"n": int, "prompt tokens": int}).astype({"n": str, "prompt tokens": str}).rename(columns={
            "n": "N", "prompt tokens": "Prompt tokens", "mass median": "Yes+No mass (median)",
            "mass min": "Mass min", "mass max": "Mass max", "top1 is Yes/No": "Top token Yes/No (share)",
            "AUROC (ratio)": "AUROC", "rho ratio~Age": "rho with age"}),
    }


def rs_facts(diag_dir: Path, model: str) -> dict:
    """Per-participant few-shot experiment (Implementation/diag_random_shots.py): numbers for the text and Table 6."""
    t = pd.read_csv(diag_dir / "random_shots_summary.csv")
    m = t[t["Model"] == model].set_index("Shots")
    lo_hi = m["95% CI"].str.split("-", expand=True).astype(float)
    o = t[t["Model"] != model]
    return {
        "auc": m["AUROC (per-participant sets)"], "ci": m["95% CI"], "age": m["rho age (per-participant sets)"],
        "fixed_auc": m["AUROC (fixed set)"], "all_ci_cover_half": bool(((lo_hi[0] <= 0.5) & (lo_hi[1] >= 0.5)).all()),
        "others_auc": (o["AUROC (per-participant sets)"].min(), o["AUROC (per-participant sets)"].max()),
        "others_shift": (o["AUROC (per-participant sets)"] - o["AUROC (fixed set)"]).abs().max(),
        "others_age_min": o["rho age (per-participant sets)"].min(),
        "table": t.rename(columns={"rho age (fixed set)": "rho with age (fixed set)",
                                   "rho age (per-participant sets)": "rho with age (per-participant sets)"}),
    }


def inversion_table(df_drv: pd.DataFrame) -> pd.DataFrame:
    """P(Yes) rows of table 12d, rounded for print."""
    t = df_drv[df_drv["Mode"] == "yes_no"].drop(columns=["Mode"]).copy()
    return t.rename(columns={"n": "N scored"})


def _next_table(doc: Document, ahead: int = 1) -> int:
    """Number the table added `ahead` tables from now will get (for references written before the table)."""
    return doc._chd.n_tab + ahead


# Reference list of Paper 2. Details were checked against arXiv or Crossref; preprints are cited as preprints.
P2_REFS = {
    "paper1": f"Soliman A, et al. {P1_TITLE}. Companion manuscript.",
    "nhanes": P1_REFS["nhanes"],
    "xgboost": P1_REFS["xgboost"],
    "tabllm": "Hegselmann S, Buendia A, Lang H, Agrawal M, Jiang X, Sontag D. TabLLM: few-shot classification of tabular "
              "data with large language models. arXiv:2210.10723. 2022.",
    "bigan": "Bigan E, Dufour S. Performance of large language models vs conventional machine learning for predicting "
             "clinical outcomes with limited data: comparative study. JMIR AI. 2026;5:e83853. doi:10.2196/83853",
    "llmselect": "Jeong DP, Lipton ZC, Ravikumar P. LLM-Select: feature selection with large language models. "
                 "arXiv:2407.02694. 2024.",
    "llmlasso": "Zhang E, Goto R, Sagan N, et al. LLM-Lasso: a robust framework for domain-informed feature selection and "
                "regularization. arXiv:2502.10648. 2025.",
    "kiciman": "K\u0131c\u0131man E, Ness R, Sharma A, Tan C. Causal reasoning and large language models: opening a new "
               "frontier for causality. arXiv:2305.00050. 2023.",
    "turpin": "Turpin M, Michael J, Perez E, Bowman SR. Language models don't always say what they think: unfaithful "
              "explanations in chain-of-thought prompting. arXiv:2305.04388. 2023.",
    "brown": "Brown TB, Mann B, Ryder N, et al. Language models are few-shot learners. arXiv:2005.14165. 2020.",
    "zhao": "Zhao TZ, Wallace E, Feng S, Klein D, Singh S. Calibrate before use: improving few-shot performance of "
            "language models. arXiv:2102.09690. 2021.",
    "lu": "Lu Y, Bartolo M, Moore A, Riedel S, Stenetorp P. Fantastically ordered prompts and where to find them: "
          "overcoming few-shot prompt order sensitivity. In: Proceedings of the 60th Annual Meeting of the Association for "
          "Computational Linguistics; 2022:8086-8098. doi:10.18653/v1/2022.acl-long.556",
    "phi": "Microsoft. Phi-4-Mini technical report: compact yet powerful multimodal language models via mixture-of-LoRAs. "
           "arXiv:2503.01743. 2025.",
    "llama": "Grattafiori A, Dubey A, Jauhri A, et al. The Llama 3 herd of models. arXiv:2407.21783. 2024.",
    "medgemma": "Sellergren A, Kazemzadeh S, Jaroensri T, et al. MedGemma technical report. arXiv:2507.05201. 2025.",
    "gemma": "Gemma Team. Gemma 3 technical report. arXiv:2503.19786. 2025.",
    "lasso": "Tibshirani R. Regression shrinkage and selection via the lasso. J R Stat Soc Series B Stat Methodol. "
             "1996;58(1):267-288. doi:10.1111/j.2517-6161.1996.tb02080.x",
    "kappa": "Cohen J. A coefficient of agreement for nominal scales. Educ Psychol Meas. 1960;20(1):37-46. "
             "doi:10.1177/001316446002000104",
    "shap": "Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for "
            "trees. Nat Mach Intell. 2020;2(1):56-67. doi:10.1038/s42256-019-0138-9",
}


def build_paper2(model_names: list[str], df_pred, df_stack, df_eff, df_drv, df_topk, df_rank_all, df_biased,
                 df_critic_agg, df_critic_full, df_ref, df_faith, df_uni, ss, cs) -> Path:
    """Build Paper 2: the full evaluation of small open-weight LLMs on four tabular CHD tasks.

    Methods describe all four experiments, Results report each in full (prediction with the few-shot diagnostics,
    variable selection with the small-sample experiment, causal critique with the structured prompt, explanation
    faithfulness), and one Discussion and Limitations section closes the paper.
    """
    diag = TAB.parent / "diagnostics"
    models_str = ", ".join(model_names)
    f = inversion_facts(df_pred, df_drv)
    k0, kmax = 0, max(f["shots"])
    mf = mass_facts(diag, f["model"])
    rs = rs_facts(diag, f["model"])
    av = age_vs_llm()
    stack = _ix(df_stack)["AUROC"]
    wide = df_pred.pivot_table(index=["Model", "Shots"], columns="Mode", values="AUROC")
    n_yes_better, n_cfg = int((wide["yes_no"] > wide["verbalized"]).sum()), len(wide)
    lr_curve = df_eff.xs("Logistic regression (L2)", level=0)[("AUROC (eval set)", "mean")]
    m10, full = ss["means10"], ss["full48"]
    dl, du, da, hy = (ss["diff"][(10, "LASSO")], ss["diff"][(10, "Univariate AUROC")], ss["diff"][(10, "Age only")],
                      ss["hybrid"])
    dc = ss["diff"][(10, "Clinical prior")]
    sm, sc = cs["summary"], cs["main"]
    MG, GM, PH, LL = "MedGemma-4B-IT", "Gemma-3-4B-IT", "Phi-4-mini-instruct", "Llama-3.2-3B-Instruct"
    n_ord = len(cs["orders"])
    # The wording below depends on these findings; stop the build if a rerun changes any of them.
    assert (dl.loc[50:1000, "mean"] > 0).all() and dl.loc[2500, "mean"] < 0
    assert (dc["mean"].abs() < 0.01).all() and (hy.loc[50:500, "mean"] > 0).all()
    ranked = [c for c in m10.columns if c != "Age only"]
    assert all((t.groupby(level="n_train").mean().loc[50:250, ranked].max(axis=1)
                < t.groupby(level="n_train").mean().loc[50:250, "Age only"]).all() for t in ss["by_k"].values())
    assert cs["improved"] == [MG, GM] and len(cs["better"][MG]) == n_ord and len(cs["better"][GM]) == 2
    assert not cs["better"][PH] and not cs["better"][LL] and sc.max() < 0.41 and cs["chol"][GM] == 1
    assert sc[GM] == cs["range"][GM][1]
    ex = extractor_facts(TAB.parent / "diagnostics", df_faith)
    g_faith = df_faith[df_faith["Condition"] == "grounded"]
    u_faith = df_faith[df_faith["Condition"] == "ungrounded"]

    doc = init_doc(
        "Do Small Open-Weight Language Models Know When Not to Trust the Data? "
        "A Baseline-Anchored Evaluation of Prediction, Variable Selection, Causal Critique, and Explanation Faithfulness in CHD",
        "Paper 2: Small Open-Weight Language Models on Four Tabular CHD Tasks (v7)"
    )
    add_abstract(
        doc,
        f"Small open-weight language models are proposed as tabular clinical predictors, variable selectors, causal "
        f"reviewers and explainers, but these uses are usually studied separately, on different data. We evaluated "
        f"{len(model_names)} models ({models_str}) with deterministic local decoding on NHANES coronary heart disease (CHD) "
        f"data (37,079 adults, 48 predictors). Four experiments, each with a classical reference, covered (A) prediction "
        f"with 0 to 32 in-context examples, scored by stated probability and by "
        f"next-token P(Yes); (B) ranking of the 48 variables from names and units alone; (C) classification of 21 "
        f"age-adjusted associations as risk factor, reverse causation, confounding, detection bias or null; and (D) "
        f"faithfulness of written explanations to TreeSHAP attributions. The best prediction (AUROC "
        f"{df_pred['AUROC'].max():.3f}) matched logistic regression trained on "
        f"100 rows and fell short of age alone ({av['age']:.3f}). In-context examples never helped, and for "
        f"{f['model']} they removed the zero-shot signal (AUROC {f['auc'][k0]:.3f} at 0 shots, "
        f"{_rng(rs['auc'].values, '{:.3f}')} with per-participant examples). Rankings from names alone came close to "
        f"LASSO and beat a LASSO ranking fitted on 50 to 250 rows. At those sizes, however, an analyst's prior did as well "
        f"and age alone did better. Agreement on causal labels was poor (kappa {_rng(_ix(df_critic_agg)[KAPPA_COL])}; "
        f"{_rng(sc)} with a structured prompt) and changed with the order of the categories. Explanations were "
        f"mostly correct only when the SHAP values were supplied (top-5 claim precision "
        f"{_rng(g_faith['Claim precision (top 5)'])} against {_rng(u_faith['Claim precision (top 5)'])}). Small "
        f"open-weight models did not replace simple baselines in any of the four tasks.",
        "Open-Weight Language Models, Coronary Heart Disease, Tabular Prediction, Variable Selection, Causal "
        "Critique, Explanation Faithfulness, NHANES"
    )

    cite = Citations(P2_REFS)
    # ---------------------------------------------------------------- 1. Introduction
    add_heading(doc, "1. Introduction", level=1)
    doc.add_paragraph(
        "Language models are increasingly suggested for four jobs in tabular clinical research: predicting an "
        "outcome from a record, choosing which variables to measure, judging whether an observed association is "
        "causal, and explaining what a risk model does. These uses are usually studied separately, on different data and "
        "often with larger models, so it is hard to see what a small, locally run model adds. We test all four on one "
        f"leakage-free dataset, with the same participants and the same four small open-weight models ({models_str}). Every "
        "language-model result has a classical counterpart (Figure 1). Prediction is compared with learning curves, "
        "variable selection with data-driven and clinical rankings, causal critique with an analyst's labels, and "
        "explanations with TreeSHAP attributions. The leakage-free benchmark itself is reported in Paper 1 "
        f"{cite('paper1')}.")
    add_heading(doc, "1.1 Related work", level=2)
    doc.add_paragraph(
        f"Prediction. TabLLM turned table rows into text and classified them with a language model, which was fine-tuned "
        f"when labelled rows were used. It was competitive with gradient-boosted trees, especially when very few labelled "
        f"rows were available {cite('tabllm')}. In three recent clinical datasets, a proprietary and an open-weight model "
        f"outperformed conventional machine learning on average when fewer than 50 patients were available for training, and "
        f"contextual information in the prompt was key to that advantage {cite('bigan')}. Examples placed in the prompt can improve a model without training "
        f"{cite('brown')}, but the result can move between near chance and near the best reported accuracy with the choice "
        f"and order of the examples {cite('zhao', 'lu')}.")
    doc.add_paragraph(
        f"Variable selection. LLM-Select asked language models to score variables from their names and a task "
        f"description, and reported performance competitive with the least absolute shrinkage and selection operator (LASSO) without access to training data "
        f"{cite('llmselect')}. LLM-Lasso used language-model scores to set the LASSO penalty of each variable and "
        f"outperformed standard LASSO in biomedical case studies {cite('llmlasso')}.")
    doc.add_paragraph(
        f"Causal judgment and explanation. Large models have performed well on benchmarks of causal reasoning, with "
        f"unpredictable failures {cite('kiciman')}. Explanations that models give of their own answers can be plausible "
        f"but misleading {cite('turpin')}. Our explanation task differs in that the model explains the prediction of "
        f"another model, whose attributions are known, so each claim can be checked.")
    doc.add_paragraph(
        "This study compares all four uses in one clinical dataset with small models that run locally. It also includes "
        "two references that such studies can omit, namely a single strong predictor (age) and an analyst's prior.")
    add_native_figure(doc, lambda: F.design_p2(model_names, df_eff, df_topk),
                      "The four experiments and their classical references.")

    # ---------------------------------------------------------------- 2. Methods
    add_heading(doc, "2. Methods", level=1)
    add_heading(doc, "2.1 Data, split and models", level=2)
    doc.add_paragraph(
        "The data come from the National Health and Nutrition Examination Survey (NHANES) "
        f"{cite('nhanes')}. The cohort, cleaning and 80/20 stratified split are those of Paper 1 {cite('paper1')}. A "
        "participant has CHD if they answered yes to NHANES item MCQ160C, which asks whether a doctor or other health "
        "professional has ever told them that they had coronary heart disease; these labels agree with the public CDC files "
        "for every participant. We "
        f"evaluated Phi-4-mini-instruct {cite('phi')}, Llama-3.2-3B-Instruct, a small model of the Llama 3 family "
        f"{cite('llama')}, MedGemma-4B-IT {cite('medgemma')} and Gemma-3-4B-IT {cite('gemma')}. "
        "All language-model experiments use one evaluation set of 400 test participants (100 with CHD, 300 without), so "
        "every model and every classical reference is scored on the same people. The models ran locally with greedy "
        "decoding, and because every response was cached, reruns reproduce the same answers.")
    add_heading(doc, "2.2 Experiment A: prediction", level=2)
    doc.add_paragraph(
        "Each participant's 48 predictors are written as a short clinical record with units (Figure 2). For each model we used "
        "k = 0, 8, 16 or 32 balanced in-context examples from the training split. Two scores were read, the "
        "probability the model writes and the next-token ratio P(Yes) = p('Yes') / (p('Yes') + p('No')). The "
        f"reference is the learning curve of L2 logistic regression and XGBoost {cite('xgboost')} trained on 100 to 10,000 "
        "rows (mean of five subsamples), plus logistic regression on age alone. A stacking test asks whether the best "
        "language-model score adds to full-data XGBoost.")
    add_native_figure(doc, F.design_p3, "Experiment A: evaluation set, prompts, scoring, classical anchoring and diagnostics.")
    add_heading(doc, "2.3 Experiment B: variable selection", level=2)
    doc.add_paragraph(
        "Each model scored the importance of every predictor for CHD from its label and unit alone, one prompt per "
        f"variable, without seeing any records, as in LLM-Select {cite('llmselect')} (Figure 3). "
        "Logistic regression and XGBoost were trained on the top k variables "
        f"(k = 2 to 20) of each ranking and compared with LASSO {cite('lasso')}, "
        "gradient boosting importance, univariate area under the receiver operating characteristic curve (AUROC), mutual "
        "information, an analyst's clinical prior and random orderings.")
    doc.add_paragraph(
        f"Because a ranking that needs no data should matter most when data are scarce, we also drew {ss['draws']} "
        f"stratified samples at each of {len(ss['sizes'])} training sizes "
        f"({', '.join(f'{n:,}' for n in ss['sizes'])} rows), each with at least five cases. LASSO and univariate "
        "rankings were refitted on each sample (ties among zero LASSO coefficients broken at random), while the "
        "language-model and clinical rankings stayed fixed. Logistic regression was trained on the top 4, 6 or 10 "
        "variables of each ranking and scored on the full test split. Three models on all 48 variables were added, "
        "including a LASSO whose penalty on each variable is lowered according to the mean language-model rank, an idea "
        f"close to LLM-Lasso {cite('llmlasso')}. "
        "Sizes, rankings and measures were fixed before the run. The age-only model was added afterwards, because "
        "every ranking places age first or second, and is a post hoc comparison.")
    add_native_figure(doc, F.design_p4, "Experiment B: scoring predictors from names and units, rankings and top-k evaluation.")
    add_heading(doc, "2.4 Experiment C: causal critique", level=2)
    doc.add_paragraph(
        "Each model saw 21 age-adjusted associations with CHD (odds ratio and 95% CI) from the study data and chose "
        "one of five categories: risk factor, reverse causation, confounded marker, detection bias or no meaningful "
        "association. An analyst labelled each association beforehand. The key test is whether models recognise the "
        "inverse associations of cholesterol, pulse and blood pressure as the result of treatment after diagnosis. "
        f"Agreement is measured with Cohen's kappa {cite('kappa')} (Figure 4).")
    doc.add_paragraph(
        "Because a poor score could reflect a terse prompt, we ran two alternatives on the same items and models. The first "
        "gave fuller category definitions only. The second was a structured prompt with the same definitions, one worked "
        "example per category from other diseases (gout, glaucoma, lung cancer, migraine) and up to five sentences of "
        f"reasoning before the label, and it was also run with the categories listed in {n_ord - 1} rotated "
        "orders. The prompts and the criterion for improvement (a 95% paired bootstrap interval for the change in "
        "kappa that excludes zero) were fixed before the run, and no prompt was revised afterwards.")
    add_native_figure(doc, F.design_p5, "Experiment C: observed associations, critique prompt, categories, reference labels and agreement.")
    add_heading(doc, "2.5 Experiment D: explanation faithfulness", level=2)
    doc.add_paragraph(
        "For 40 stratified test participants we computed exact variable-level TreeSHAP attributions "
        f"{cite('shap')} of the "
        "leakage-free XGBoost model. Each model explained each participant's predicted risk twice in a short text, once with "
        "the top SHAP attributions supplied (grounded) and once with only the record and the risk (ungrounded; Figure 5). "
        "Phi-4-mini-instruct extracted every claim as a (variable, direction) pair. The pairs were scored against TreeSHAP "
        "for top-5 precision, top-3 recall, direction accuracy and the share of unsupported claims, alongside a "
        "template explanation as reference. Because this extractor is also one of the evaluated models, "
        "Llama-3.1-8B-Instruct repeated the extraction from the same explanations with the same prompt, and both "
        "extractors were checked on the template explanations, whose claims are known. Intervals resample the 40 "
        "participants (5,000 times).")
    add_native_figure(doc, F.design_p6, "Experiment D: participants, SHAP attributions, explanation conditions, claim extraction and scoring.")
    add_heading(doc, "2.6 Statistical comparison", level=2)
    doc.add_paragraph(
        "AUROC intervals use stratified bootstrap resampling. In the unified comparison every model is compared with "
        "L2 logistic regression trained on the full training split, using a paired bootstrap of the AUROC difference "
        "(1,000 draws). Because the evaluation set is enriched for cases, Brier scores are recalibrated before "
        "comparison and the area under the precision-recall curve (AUPRC) does not carry over to the natural prevalence of about 4%.")

    # ---------------------------------------------------------------- 3. Results
    add_heading(doc, "3. Results", level=1)
    add_heading(doc, "3.1 All models on the same participants", level=2)
    uni = _ix(df_uni)
    top, xg_u, lr_u = uni.iloc[0], uni.loc["XGBoost"], uni.loc["Logistic regression (L2)"]
    assert uni.index[0] == "Stacked ensemble (classical only)"
    doc.add_paragraph(
        f"Table 1 and Figure 6 compare every model on the same 400 participants. The stacked ensemble of classical models "
        f"ranked first (AUROC {top['AUROC']:.3f}), with XGBoost ({xg_u['AUROC']:.3f}) and logistic regression "
        f"({lr_u['AUROC']:.3f}) almost level with it. No language-model configuration reached the AUROC of logistic "
        f"regression on age alone ({av['age']:.3f}).")
    low = df_uni[df_uni["Parse rate"] < 0.95]
    assert len(low) == 1
    add_df_table(doc, leaderboard_table(df_uni),
                 "Unified leaderboard: classical models, ensembles and open-weight LLMs on the shared set of 400 participants "
                 "(100 cases). P(Yes): next-token probability; stated: probability written by the model. Differences and "
                 "p-values use a paired bootstrap (1,000 draws) against L2 logistic regression trained on the full training split; the "
                 f"same model trained on 100 rows reaches AUROC {lr_curve.loc[100]:.3f}. The set is enriched for cases, so only the "
                 "recalibrated Brier score is shown. Nearly all LLM answers could be parsed, except "
                 f"{leaderboard_table(low)['Model'].iat[0]} ({low['Parse rate'].iat[0]:.0%}); missing scores were set to "
                 "the median.")
    add_native_figure(doc, F.fig_unified, "Unified comparison on the shared 400-participant set: AUROC with 95% CI for every model (A; blue: classical, red: open-weight LLM, green: ensemble) and ROC of the best model in each family (B).")

    add_heading(doc, "3.2 Experiment A: prediction", level=2)
    t_pred = _next_table(doc)
    add_df_table(doc, prediction_table(df_pred),
                 "Prediction results for every model, scoring mode and shot count. " + PRED_NOTE + " Values can "
                 "therefore differ slightly from the leaderboard, which uses 1,000 draws and sets missing scores to the median.")
    doc.add_paragraph(
        f"Next-token P(Yes) ranked participants better than stated probabilities in {n_yes_better} of {n_cfg} model "
        f"and shot combinations (Table 2), and adding examples never improved on the best zero-shot result. The best "
        f"configuration matched logistic regression trained on 100 rows ({lr_curve.loc[100]:.3f}; Table 3, Figure 7) and was far below the "
        f"full-data model ({lr_curve.iloc[-1]:.3f}). Stacking the best language-model score with XGBoost did not "
        f"improve AUROC ({stack.iloc[2]:.3f} against {stack.iloc[0]:.3f}; Table 4). On the same 400 participants, a logistic "
        f"regression on age alone reached AUROC {av['age']:.3f} (95% CI {av['ci']}). Every language-model "
        f"configuration scored lower (best {av['best']:.3f}), so much of what the models capture may be the age gradient.")
    eff_flat = df_eff.copy()
    eff_flat.columns = [f"{a} {b}" for a, b in eff_flat.columns]
    eff_flat = eff_flat.reset_index()
    eff_flat["n_train"] = eff_flat["n_train"].astype(str)
    add_df_table(doc, eff_flat, "Classical learning curves: L2 logistic regression and XGBoost by number of training rows.")
    add_df_table(doc, df_stack, "Stacking test: does the best language-model score add to full-data XGBoost?")
    add_native_figure(doc, lambda: F.fig_sample_efficiency(df_eff, df_pred), "Classical learning curves (mean of five subsamples) with every language-model configuration placed at its number of in-context examples (stars: P(Yes); squares: stated probability).")

    add_heading(doc, f"3.2.1 Few-shot loss of the P(Yes) signal in {f['model']}", level=3)
    t_drv, t_mass, t_rs = _next_table(doc, 1), _next_table(doc, 2), _next_table(doc, 3)
    rows_txt = "; ".join(f"{k} shots: AUROC {f['auc'][k]:.3f} (95% CI {f['ci'][k]}), rho with age {f['age'][k]:+.2f}"
                         for k in sorted(f["auc"]))
    doc.add_paragraph(
        f"With P(Yes) scoring and the main protocol's fixed example set, {f['model']} ranked participants in the "
        f"right direction at 0 shots and in the wrong direction at {', '.join(str(k) for k in f['shots'])} shots "
        f"({rows_txt}). The upper confidence limit at {kmax} shots is below 0.5, so for this example set the "
        f"reversal is not sampling noise. Table {t_drv} gives the Spearman correlation of every model's P(Yes) with "
        f"the outcome and with four strong predictors. At 0 shots {f['model']} scores rise with age, "
        f"glycohemoglobin, systolic pressure and glucose, like the other models. With examples in the prompt these "
        f"correlations turn negative and grow with the number of examples. Its stated probabilities show no such "
        f"reversal, and their correlation with the outcome stays between {f['verb_min_label']:+.2f} and "
        f"{f['verb_max_label']:+.2f}. The three other models keep positive correlations with age at every shot "
        f"count (lowest {f['others_min_age']:+.2f}).")
    doc.add_paragraph(
        f"We checked the scoring path before attributing this to the model. The P(Yes) values in Table {t_pred} are "
        f"reproduced exactly from the response cache. The tokenizer pads on the left, so the score is read at the last "
        f"prompt token, and each Yes and No variant is a single token. At about {PROMPT_TOKENS_K32:,} tokens, the "
        f"{kmax}-shot prompt is well inside the model's context window. The same code gives positive rankings "
        f"for the other three models.")
    mass_txt = ", ".join(f"{mf['mass'][k]:.2f} at {k}" for k in mf["shots"])
    doc.add_paragraph(
        f"The ratio P(Yes) / (P(Yes) + P(No)) would carry little information if the model placed almost no "
        f"probability on either answer. We therefore reran {mf['n']} participants one prompt at a time and recorded "
        f"the full next-token distribution (Table {t_mass}). {f['model']} placed a median Yes plus No probability of "
        f"{mass_txt} shots (range {mf['mass_min']:.2f} to {mf['mass_max']:.2f}), and most of the remainder went to "
        f"\"{mf['leftover_token']}\", the start of an explanation. Yes or No was the most likely next token in at least "
        f"{mf['top_yesno_min']:.0%} of prompts at every shot count, which shows that the mass does not collapse at long "
        f"prompts. On this subset AUROC still fell from {mf['auc'][0]:.3f} to {mf['auc'][max(mf['shots'])]:.3f}. "
        f"{mf['other_model']} placed a median {mf['other_mass_lo']:.2f} to {mf['other_mass_hi']:.2f} on Yes or No. "
        f"Single-prompt ratios agreed closely with the batched pipeline values (Spearman {mf['rank_min']:.2f} to "
        f"{mf['rank_max']:.2f} for {f['model']}).")
    rs_rows = "; ".join(f"{k} shots: AUROC {rs['auc'][k]:.3f} (95% CI {rs['ci'][k]}), rho with age {rs['age'][k]:+.2f}"
                        for k in rs["auc"].index)
    doc.add_paragraph(
        f"Because the main protocol shows every participant the same seeded example set, we repeated the few-shot "
        f"runs on all 400 participants with a different balanced example set for each participant (Table {t_rs}). "
        f"{f['model']} no longer fell below chance ({rs_rows})"
        + ("; every confidence interval includes 0.5" if rs["all_ci_cover_half"] else "")
        + f". The model therefore loses its zero-shot signal (AUROC {f['auc'][k0]:.3f}) whenever examples are added, "
        f"while the reversal against age depends on the particular fixed set. The other three models reached AUROC "
        f"{rs['others_auc'][0]:.3f} to {rs['others_auc'][1]:.3f} with per-participant examples, within "
        f"{rs['others_shift']:.3f} of their fixed-set values, and their scores kept rising with age (lowest rho "
        f"{rs['others_age_min']:+.2f}).")
    add_df_table(doc, inversion_table(df_drv),
                 "Spearman correlation of next-token P(Yes) with the outcome and with key predictors, by model and shot "
                 "count (400 participants).")
    add_df_table(doc, mf["table"],
                 f"Probability placed on Yes or No at the answer position, by model and shot count ({mf['n']} "
                 "participants, one prompt per forward pass).")
    add_df_table(doc, rs["table"],
                 "Next-token P(Yes) with one fixed example set (main protocol) and with a different example set for "
                 "each participant, by model and shot count (400 participants).")

    add_heading(doc, "3.3 Experiment B: variable selection", level=2)
    t = df_topk.set_index(["Learner", "Ranking"])["10"]
    llm10 = t[[i for i in t.index if i[0] == "Logistic regression" and i[1].startswith("LLM-Select")]]
    doc.add_paragraph(
        f"With the top 10 variables, logistic regression reached AUROC {_rng(llm10.values, '{:.3f}')} on the "
        f"language-model rankings against {t.loc[('Logistic regression', 'LASSO')]:.3f} for LASSO fitted on the full "
        "training split (Table 8, Figure 8). Table 9 gives the rank that each method assigned to variables with known "
        "reverse causation or bias, and Figure 9 shows how far the rankings agree with one another.")
    add_df_table(doc, df_topk, "Top-k test AUROC for the language-model, data-driven, clinical and random rankings.")
    add_df_table(doc, df_biased, "Ranks given to known reverse-causation and biased variables by each selection method.")
    add_native_figure(doc, lambda: F.fig_topk(df_topk), "Test AUROC of logistic regression (A) and XGBoost (B) trained on the top-k variables of each ranking (thick lines: language models and clinical prior; dashed: random).")
    add_table_figure(doc, lambda d: shaded_matrix(d, F.rank_agreement(df_rank_all), -1, 1),
                     "Spearman agreement between the variable rankings (red: agreement, blue: disagreement).")
    add_heading(doc, "3.3.1 Variable selection with few labelled rows", level=3)
    tab = m10.copy()
    tab.columns = [c if c == "Age only" else f"{c}, top 10" for c in tab.columns]
    tab = tab.join(full.rename(columns=lambda c: f"{c}, all 48"))
    tab.insert(0, "Training rows", [f"{n:,}" + (" (full)" if n == ss["n_full"] else "") for n in tab.index])
    add_df_table(doc, tab, f"Mean test AUROC by number of training rows ({ss['draws']} draws per size; one fit for the "
                           "full split).")
    cell = lambda r: f"{r['mean']:+.3f} ({r['lo']:+.3f} to {r['hi']:+.3f}); {r['win']:.0%}"
    pt = pd.DataFrame([{"Training rows": f"{n:,}", "k": k,
                        **{f"vs {c}": cell(ss["diff"][(k, c)].loc[n])
                           for c in ["LASSO", "Univariate AUROC", "Clinical prior", "Age only"]}}
                       for n in ss["sizes"] for k in sorted(ss["by_k"])])
    add_df_table(doc, pt, "Paired difference in test AUROC, language-model rankings (mean of 4) minus each comparator: "
                          "mean (2.5th to 97.5th percentile across draws); share of draws in which the language models "
                          "did better.")
    add_native_figure(doc, lambda: F.fig_small_sample(ss), "Mean test AUROC by number of training rows for the top-10 "
                      "variables of each ranking (A) and for models on all 48 variables (B). Dashed line: age alone.")
    doc.add_paragraph(
        f"With 10 variables, the language-model rankings beat the LASSO ranking by "
        f"{_rng(dl.loc[50:250, 'mean'], '{:.3f}')} AUROC at 50 to 250 rows and did better in "
        f"{_rng(dl.loc[50:250, 'win'], '{:.0%}')} of draws (Tables 10 and 11, Figure 10). The gain shrank to {dl.loc[500, 'mean']:.3f} at 500 rows and "
        f"{dl.loc[1000, 'mean']:.3f} at 1,000, and from 2,500 rows LASSO was ahead. Against the simpler univariate "
        f"ranking the gain at 50 to 250 rows was smaller ({_rng(du.loc[50:250, 'mean'], '{:.3f}')}), so part of the "
        f"advantage reflects how unstable LASSO is with a handful of cases.")
    assert dl.loc[50:250, "mean"].min() > dl.loc[500, "mean"] > dl.loc[1000, "mean"]
    doc.add_paragraph(
        f"Two comparisons limit this result. The clinical prior performed as well as the language models at every size "
        f"(mean differences within {dc['mean'].abs().max():.3f}), so the benefit comes from prior knowledge in general and "
        f"is not specific to language models. Age alone reached AUROC {m10['Age only'].iloc[0]:.3f}. With 10 "
        f"variables the language-model rankings fell short of it by {_rng(-da.loc[50:250, 'mean'], '{:.3f}')} at 50 to "
        f"250 rows, were level at 500 ({da.loc[500, 'mean']:+.3f}), and were ahead only from 1,000 rows "
        f"({da.loc[1000, 'mean']:+.3f}).")
    doc.add_paragraph(
        f"Using the language-model ranking as a prior inside LASSO raised AUROC over plain LASSO by "
        f"{_rng(hy.loc[50:500, 'mean'], '{:.3f}')} at 50 to 500 rows, in {_rng(hy.loc[50:500, 'win'], '{:.0%}')} of "
        f"draws, and made no difference with the full split. The ranges across draws are wide and include zero for "
        f"this comparison at every size. Because all models share one test split, these ranges describe variation between "
        f"training samples only and are not confidence intervals for a new population.")

    add_heading(doc, "3.4 Experiment C: causal critique", level=2)
    t_crit = _next_table(doc)
    tab_ci = critic_ci_table(df_critic_agg, cs["ci"])
    tab_ci.attrs["widths"] = [1.9, 1.75, 1.75, 1.3]
    add_df_table(doc, tab_ci, "Causal critique agreement with the reference labels: Cohen's kappa and raw agreement, "
                 "with 95% bootstrap intervals over the 21 associations (5,000 resamples), and whether cholesterol was "
                 "labelled reverse causation.")
    add_df_table(doc, df_ref, "Reference labels for the 21 observed NHANES associations.")
    f_conf = doc._chd.n_fig + 1
    add_table_figure(doc, lambda d: _confusion_tables(d, df_critic_full, df_critic_agg),
                     "Reference label (rows) against each model's label (columns), counts of the 21 associations; darker cells hold more associations.")
    doc.add_paragraph(
        f"With the original prompt, kappa was {_rng(_ix(df_critic_agg)[KAPPA_COL])} (Table 12, Figure 11) against the reference "
        f"labels in Table 13. Three models used "
        f"'{_top_label(df_critic_full, df_critic_agg)}' as a default label, and {MG} labelled most associations reverse "
        "causation. None labelled the cholesterol association correctly. " + critic_ci_text(cs["ci"]))
    r2 = cs["rater2"]
    if r2 is not None:
        hr = r2.loc["Reference rater vs second rater"]
        ms = r2.drop("Reference rater vs second rater")
        doc.add_paragraph(
            f"A second rater, blinded to the reference labels and to every model answer, labelled the same 21 "
            f"associations from the information the models were given. Agreement between the two human raters was "
            f"kappa {hr['Kappa']:.2f} (95% CI {hr['Kappa lo']:.2f} to {hr['Kappa hi']:.2f}; raw agreement "
            f"{hr['Agreement']:.2f}). Against the second rater, model kappa was {_rng(ms['Kappa'])}.")
        tab_r2 = pd.DataFrame({"Comparison": r2.index,
                               "Cohen's kappa (95% CI)": [f"{r.Kappa:.2f} ({r['Kappa lo']:.2f} to {r['Kappa hi']:.2f})" for _, r in r2.iterrows()],
                               "Agreement (95% CI)": [f"{r.Agreement:.2f} ({r['Agreement lo']:.2f} to {r['Agreement hi']:.2f})" for _, r in r2.iterrows()]})
        add_df_table(doc, tab_r2, "Agreement with the second, blinded rater (95% bootstrap intervals over the 21 associations).")
    add_heading(doc, "3.4.1 Does a structured prompt help?", level=3)
    doc.add_paragraph(
        f"The original prompt was rerun as a control and reproduced the labels in Figure {f_conf} for at least "
        f"{int(sm.xs('original', level=1)['Same as pipeline'].min())} of {cs['n']} associations per model, so its "
        f"kappa differs slightly from Table {t_crit} for two models.")
    lab = {"original": "Original", "definitions": "Definitions only", "structured": "Structured"}
    tab = pd.DataFrame([{"Model": m, "Prompt": lab[a],
                         "Kappa (95% CI)": f"{r['Kappa']:.2f} ({r['Kappa lo']:.2f} to {r['Kappa hi']:.2f})",
                         "Change vs original (95% CI)": "reference" if a == "original" else
                             f"{r['Change']:+.2f} ({r['Change lo']:+.2f} to {r['Change hi']:+.2f})",
                         "Agreement": f"{r['Agreement']:.2f}",
                         f"Reverse causation found (of {cs['n_rc']})": int(r["RC found"]),
                         "Reverse causation, false positives": int(r["RC false positives"]),
                         "Most common label (share)": f"{r['Top label'].replace('_', ' ')} ({r['Top label share']:.0%})"}
                        for m in cs["models"] for a in lab for r in [sm.loc[(m, a)]]])
    add_df_table(doc, tab, "Causal critique with the original, definitions-only and structured prompts.")
    add_native_figure(doc, lambda: F.fig_critic_prompts(cs), "Cohen's kappa by prompt for each model, with 95% bootstrap "
                      "intervals over the 21 associations.")
    od = pd.DataFrame([{"Model": m, "Kappa, main order": f"{sc[m]:.2f}",
                        f"Kappa, range over {n_ord} orders": f"{cs['range'][m][0]:.2f} to {cs['range'][m][1]:.2f}",
                        "Orders meeting the criterion": f"{len(cs['better'][m])} of {n_ord}",
                        "Associations with the same label in every order": f"{cs['stable'][m]} of {cs['n']}",
                        "Orders labelling cholesterol reverse causation": f"{cs['chol'][m]} of {n_ord}"}
                       for m in cs["models"]])
    add_df_table(doc, od, "Sensitivity of the structured prompt to the order in which the categories are listed.")
    ch = lambda m: (f"{sm.loc[(m, 'structured'), 'Change']:+.2f}, 95% CI {sm.loc[(m, 'structured'), 'Change lo']:+.2f} "
                    f"to {sm.loc[(m, 'structured'), 'Change hi']:+.2f}")
    doc.add_paragraph(
        f"The structured prompt (Table 14, Figure 12) met the criterion for {MG} ({ch(MG)}) and {GM} ({ch(GM)}), but not for {PH} ({ch(PH)}) or "
        f"{LL} ({ch(LL)}). The gain for {MG} held in every category order. The model had started below chance, however, "
        f"because it labelled {sm.loc[(MG, 'original'), 'Top label share']:.0%} of associations reverse causation, so part "
        f"of the gain is the loss of that default. For {GM} the gain was fragile, since the main order gave its highest "
        f"kappa and only {len(cs['better'][GM])} of {n_ord} orders met the criterion. {LL} moved from one default to others, "
        f"finding {int(sm.loc[(LL, 'structured'), 'RC found'])} of {cs['n_rc']} reverse-causation items at the cost of "
        f"{int(sm.loc[(LL, 'structured'), 'RC false positives'])} false positives.")
    ph = cs["answers"].query("Model == @PH and Arm == 'structured' and Variable == 'Total-Cholesterol'")["Response"].iat[0]
    quote = "cholesterol levels are measured before the diagnosis"
    assert quote in ph
    doc.add_paragraph(
        f"Only {cs['stable'].min()} to {cs['stable'].max()} of {cs['n']} associations received the same label from a "
        f"model in all {n_ord} orders (Table 15). The written reasoning was also unreliable. For total cholesterol, {PH} stated "
        f"that \"{quote}\", although the prompt says that predictors were measured after any diagnosis. {GM} labelled "
        f"cholesterol correctly in the main order and in no other. The prompts were written with knowledge of the "
        "reference labels and of the original answers, and the gout example shows the same pattern that cholesterol "
        "requires, so a correct label there partly reflects applying a demonstrated pattern.")

    add_heading(doc, "3.5 Experiment D: explanation faithfulness", level=2)
    add_df_table(doc, df_faith, "Explanation faithfulness against TreeSHAP: grounded and ungrounded explanations and the template reference.")
    add_native_figure(doc, F.fig_shap, "Global TreeSHAP importance of the leakage-free XGBoost model: mean absolute SHAP value of the 18 strongest features, coloured by the direction of their effect.")
    add_native_figure(doc, lambda: F.fig_faithfulness(df_faith), "Grounded and ungrounded explanation faithfulness for each model (means over 40 participants).")
    doc.add_paragraph(
        f"In the XGBoost model that is being explained, age has by far the largest mean absolute SHAP value (Figure 13). "
        f"Given the SHAP attributions, the models reported them mostly correctly (top-5 claim precision "
        f"{_rng(g_faith['Claim precision (top 5)'])}; Table 16, Figure 14). Without them, precision fell to "
        f"{_rng(u_faith['Claim precision (top 5)'])} and the share of unsupported claims "
        f"was {_rng(u_faith['Unsupported claims'])}, against {_rng(g_faith['Unsupported claims'])} with them. Grounding "
        f"also raised coverage, with a top-3 recall of {_rng(g_faith['Top-3 recall'])} with SHAP values and "
        f"{_rng(u_faith['Top-3 recall'])} without.")
    add_heading(doc, "3.5.1 Does the claim extractor matter?", level=3)
    doc.add_paragraph(extractor_text(ex) + " Table 17 gives the scores under both extractors.")
    add_df_table(doc, ex["table"], "Explanation faithfulness under two claim extractors, Phi-4-mini-instruct and "
                 "Llama-3.1-8B-Instruct (means over 40 participants, same explanations and prompt).")

    # ---------------------------------------------------------------- 4. Discussion
    add_heading(doc, "4. Discussion", level=1)
    doc.add_paragraph(
        "Across four tasks, small open-weight language models did not replace simple baselines. As predictors they "
        "were worth about a hundred labelled records and ranked participants less well than age alone. Next-token "
        "probabilities were the better way to read them, but adding examples to the prompt never helped and erased "
        f"the signal of {f['model']}, which fell below chance with one fixed example set. Few-shot prompting is therefore "
        f"not a safe default, in line with earlier reports of unstable few-shot prompts {cite('zhao', 'lu')}. Each "
        "configuration, including the choice of examples, needs its own check against labelled data. A recent comparison "
        f"of two language models found an advantage over conventional machine learning below 50 training patients {cite('bigan')}. "
        "Our classical learning curves start at 100 rows, so they do not test that range.")
    doc.add_paragraph(
        "Where the task rests on prior knowledge or on information handed to the model, results were better. Rankings "
        f"from variable names alone came close to LASSO, as LLM-Select reported for larger models {cite('llmselect')}, and "
        "were more reliable than LASSO fitted on very few rows. An analyst's list did equally well, however, and age alone "
        "did better up to 250 rows, so the benefit is that of prior knowledge and not of language models as such. "
        "Explanations were faithful mainly when the SHAP values were supplied, which makes grounding a requirement for this "
        "use. This held with a second claim extractor, but the measured coverage and the share of unsupported claims "
        "depended on the extractor. Studies of this kind should therefore test their extractor on text with known claims.")
    doc.add_paragraph(
        "The models were not reliable judges of causal structure. With a short prompt they leaned on one default "
        "label. Definitions, worked examples and a reasoning step helped two of four models, but kappa stayed below "
        f"{max(v[1] for v in cs['range'].values()):.2f} in every category order, and labels changed when the same "
        "categories were listed differently. Evaluations of this kind should report more than one prompt and more "
        "than one category order.")
    add_limitations(doc, "4.1", shared_limits() + LLM_LIMITS + [
        "The evaluation set has 400 participants enriched for cases (100 with CHD), so intervals are wide and AUPRC "
        "and raw Brier scores do not carry over to the natural prevalence of about 4%.",
        ("The clinical prior was written by one analyst. The 21 causal reference labels were checked by a second, "
         "blinded rater, but 21 items still give wide kappa intervals. " if cs["rater2"] is not None else
         "The clinical prior and the 21 causal reference labels were written by one analyst. A blinded second rating "
         "is not yet available, so the reference labels are not validated, and 21 items give wide kappa intervals. ")
        + "The age-only comparison in the small-sample experiment was added after the main results were seen.",
        "Both claim extractors are language models, and one belongs to the same family as an evaluated model "
        "(Llama-3.2-3B-Instruct). The template explanations used to check them are simpler than the models' own prose, "
        "and no person has scored a sample of the extracted claims."])
    cite.write(doc)
    check_pointers(doc, {"Table 1": "Unified", "Table 2": "Prediction results", "Table 3": "learning curves", "Table 4": "Stacking",
                         "Table 8": "Top-k", "Table 9": "Ranks given", "Table 10": "Mean test AUROC", "Table 11": "Paired",
                         "Table 12": "agreement with the reference", "Table 13": "Reference labels", "Table 14": "structured",
                         "Table 15": "order", "Table 16": "faithfulness", "Table 17": "two claim extractors",
                         "Figure 1": "four experiments", "Figure 2": "Experiment A", "Figure 3": "Experiment B",
                         "Figure 4": "Experiment C", "Figure 5": "Experiment D", "Figure 6": "Unified", "Figure 7": "learning curves",
                         "Figure 8": "top-k", "Figure 9": "Spearman", "Figure 10": "training rows", "Figure 11": "Reference label",
                         "Figure 12": "kappa by prompt", "Figure 13": "TreeSHAP importance", "Figure 14": "faithfulness"})
    moved = to_supplement(doc, P2_SUPPLEMENT)
    caps = {c.split(".")[0]: c for *_, c in doc._chd.items}
    for old, words in {"Table 5": "Spearman correlation", "Table 13": "Reference labels", "Table 17": "two claim extractors",
                       "Table 8": "Top-k", "Table 16": "faithfulness against"}.items():
        assert words in caps[moved[old]], (old, moved[old], caps[moved[old]])
    return finish(doc, DOC_OUT / "Paper2_LLM_Evaluation_v7.docx",
                  overview_p2(model_names, df_pred, df_topk, df_critic_agg, df_faith, df_uni, df_eff, ss, cs))


KAPPA_COL = "Cohen's kappa"


def _top_label(df_full: pd.DataFrame, df_agg: pd.DataFrame) -> str:
    """Return the category the language models used most often across all associations."""
    return df_full[list(_ix(df_agg).index)].stack().value_counts().index[0].replace("_", " ")


def _confusion_tables(doc: Document, df_full: pd.DataFrame, df_agg: pd.DataFrame) -> None:
    """Add one shaded confusion table per model: reference category against the model's label."""
    cats = ["risk_factor", "reverse_causation", "confounded_marker", "detection_bias", "no_meaningful_association"]
    short = {"risk_factor": "Risk factor", "reverse_causation": "Reverse causation", "confounded_marker": "Confounded",
             "detection_bias": "Detection bias", "no_meaningful_association": "Null", "unparsed": "Unparsed"}
    agg = _ix(df_agg)
    for m in agg.index:
        lab = df_full[m].where(df_full[m].isin(cats), "unparsed")
        cols = cats + (["unparsed"] if (lab == "unparsed").any() else [])
        cm = pd.crosstab(df_full["Reference"], lab).reindex(index=cats, columns=cols, fill_value=0)
        cm.index = [short[c] for c in cm.index]
        cm.columns = [short[c] for c in cm.columns]
        kap = agg.loc[m, "Cohen's kappa"]
        shaded_matrix(doc, cm, 0, max(1, cm.values.max()), fmt="{:.0f}", diverging=False,
                      title=f"{m} (Cohen's kappa {kap:.2f})")


def build_both() -> tuple:
    """Load the v7 result tables and build both manuscripts; returns their paths and the model names."""
    df_bench = pd.read_csv(TAB / "04_benchmark_leaderboard.csv")
    df_proto = pd.read_csv(TAB / "03_protocol_comparison.csv")
    df_imb = pd.read_csv(TAB / "06_imbalance_strategies.csv")
    df_sub = pd.read_csv(TAB / "07_subgroup_performance.csv")
    df_temp = pd.read_csv(TAB / "10b_temporal_validation.csv")
    df_eff = pd.read_csv(TAB / "12a_sample_efficiency_classical.csv")
    df_pred = pd.read_csv(TAB / "12b_llm_prediction.csv")
    df_stack = pd.read_csv(TAB / "12c_llm_stacking.csv")
    df_topk = pd.read_csv(TAB / "13d_topk_auroc.csv")
    df_rank_all = pd.read_csv(TAB / "13b_feature_rankings_all.csv")
    df_biased = pd.read_csv(TAB / "13e_rank_of_biased_variables.csv")
    df_ref = pd.read_csv(TAB / "14a_causal_reference_labels.csv")
    df_critic_full = pd.read_csv(TAB / "14b_causal_critic.csv")
    df_critic_agg = pd.read_csv(TAB / "14c_causal_critic_agreement.csv")
    df_faith = pd.read_csv(TAB / "15a_explanation_faithfulness.csv")
    df_uni = pd.read_csv(TAB / "16a_unified_leaderboard.csv")
    df_drv = pd.read_csv(TAB / "12d_llm_score_drivers.csv")

    model_names = list(dict.fromkeys(df_pred["Model"].dropna().tolist()))
    assert all("qwen" not in m.lower() for m in model_names), f"Qwen detected in {model_names}"

    summary = F.load_summary()
    df_assoc = pd.read_csv(TAB / "08_age_adjusted_associations.csv")
    df_port = pd.read_csv(TAB / "17c_portable_export_check.csv")
    df_eff_mi = pd.read_csv(TAB / "12a_sample_efficiency_classical.csv", header=[0, 1], index_col=[0, 1])
    ss = small_sample_facts(TAB.parent / "diagnostics")
    cs = critic_facts(TAB.parent / "diagnostics")
    outputs = [
        build_paper1(df_bench, df_proto, df_imb, df_sub, df_temp, summary, df_assoc, df_port, df_ref),
        build_paper2(model_names, df_pred, df_stack, df_eff_mi, df_drv, df_topk, df_rank_all, df_biased,
                     df_critic_agg, df_critic_full, df_ref, df_faith, df_uni, ss, cs),
    ]
    return outputs, model_names


def main() -> None:
    """Build both .docx manuscripts."""
    outputs, model_names = build_both()
    print(f"Generated {len(outputs)} v7 Word manuscripts for models {model_names}:")
    for p in outputs:
        print("  -", p)


if __name__ == "__main__":
    main()
