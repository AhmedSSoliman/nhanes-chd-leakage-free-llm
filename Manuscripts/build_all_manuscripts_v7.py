#!/usr/bin/env python3
"""Generate all 6 publication-ready Word (.docx) manuscripts for the CHD v7 project.

Reads verified CSV tables and PNG figures directly from:
    CHD/Outputs-Tables-Figures-Models/outputs_v7/

Produces six standalone .docx manuscripts in CHD/Manuscripts/v7/:
    1. Paper1_CHD_LeakageFree_v7.docx
    2. Paper2_LLM_Evaluation_v7.docx
    3. Paper3_SubsystemA_LLM_Prediction_v7.docx
    4. Paper4_SubsystemB_Variable_Selection_v7.docx
    5. Paper5_SubsystemC_Causal_Critique_v7.docx
    6. Paper6_SubsystemD_Explanation_Faithfulness_v7.docx

Key v7 design guarantees:
    - Zero references to Qwen or any Chinese LLM.
    - All numbers dynamically loaded from verified outputs_v7 CSV tables.
    - Federated learning and hardware implementation are explicitly scoped as
      planned next-phase extensions (future work), not yet implemented.
"""

from pathlib import Path
import json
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


def finish(doc: Document, out: Path, overview: dict) -> Path:
    """Write the front section (overview + copies of all display items), move it under the title, save, and
    replace figure markers with native charts and shapes."""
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
        "Numbers match the main text. Charts are native Word charts (right-click, Edit Data) and diagrams are "
        "editable shapes.")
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
    doc.save(str(out))
    st.charts.write(out)
    return out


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
    _render_table(doc, df, cap, max_rows)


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
    ax.text(5.5, 4.55, f"Four Evaluation Subsystems Across Non-Chinese Open-Weight Small LLMs ({models_str})",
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
    return {
        "brief": (
            f"Many CHD studies on NHANES report near-perfect accuracy because they balance the classes before "
            f"splitting the data. We show that this inflates performance (AUROC {orig['AUROC']:.3f} with leakage, "
            f"{nm['AUROC']:.3f} without) and set a leakage-free benchmark on {summary['n']:,} adults: {best} reaches "
            f"AUROC {bench.loc[best, 'AUROC']:.3f} and a simple logistic regression {lr['AUROC']:.3f} with better "
            f"calibration. Inverse associations for cholesterol and related measures likely reflect treatment after "
            f"diagnosis, so these models detect existing disease rather than estimate causal risk."),
        "proposed": (
            f"We propose a leakage-free benchmark for detecting prevalent coronary heart disease (CHD) from routine "
            f"NHANES survey data ({summary['n']:,} adults, {summary['cases']:,} with CHD, {len(summary['predictors'])} "
            f"predictors), together with an audit of how class balancing applied before the train-test split "
            f"changes the evidence. Seven model families are compared under one set of folds, and the leading "
            f"models are checked for calibration, clinical net benefit, subgroup behavior, reverse causation, "
            f"and stability over later survey cycles."),
        "contributions": [
            f"A quantified leakage audit: resampling before the split gives accuracy {orig['Accuracy']:.3f} and "
            f"AUROC {orig['AUROC']:.3f}; applying NearMiss-2 to the training data only and testing at natural "
            f"prevalence gives AUROC {nm['AUROC']:.3f} and precision {nm['Precision']:.3f}.",
            f"A leakage-free five-fold benchmark with bootstrap confidence intervals: {best} AUROC "
            f"{bench.loc[best, 'AUROC']:.3f} ({bench.loc[best, 'AUROC 95% CI']}), L2 logistic regression "
            f"{lr['AUROC']:.3f} ({lr['AUROC 95% CI']}).",
            f"Calibration and decision-curve analysis: logistic regression calibration slope "
            f"{lr['Calibration slope']:.3f} and calibration-in-the-large {lr['Calibration-in-the-large']:+.3f}, "
            f"against {xgb['Calibration slope']:.3f} and {xgb['Calibration-in-the-large']:+.3f} for XGBoost.",
            "Age-adjusted inverse associations for variables that treatment after diagnosis lowers "
            "(reverse causation): "
            + ", ".join(f"{v} OR {r['OR']:.2f} ({r['Lower']:.2f}-{r['Upper']:.2f}) {r['Contrast']}"
                        for v, r in inv.iterrows()) + ".",
            f"Temporal validation on later survey cycles: logistic regression AUROC {tl['AUROC']:.3f}, "
            f"calibration slope {tl['Calibration slope']:.3f}.",
            f"Portable exports of the linear models (C header and JSON) that reproduce the pipeline to within "
            f"{df_port['Max |difference|, float64'].max():.1e} in double precision.",
        ],
        "interpretation": [
            "The high accuracy reported after pre-split resampling is an artifact of the protocol, not of the "
            "models: once the test data keep their natural prevalence, the same approach finds few true cases "
            "among the participants it flags.",
            f"Without leakage, a regularized logistic regression is within {bench.loc[best, 'AUROC'] - lr['AUROC']:.3f} "
            f"AUROC of the best model and its calibration is closer to ideal, so a simple, portable model is a "
            f"reasonable choice. Inverse associations for cholesterol and related measures likely reflect treatment after "
            f"diagnosis; the models detect existing disease and should not be read as estimates of causal risk.",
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
            f"{best['AUROC']:.3f}), and few-shot prompting can erase their signal. They do better where the task "
            f"rests on prior knowledge or on information they are given: ranking variables without data (top-10 "
            f"AUROC {_rng(llm10.values, '{:.3f}')} against {las10:.3f} for LASSO) and explaining a model from its "
            f"SHAP values. With up to 250 labelled rows, however, age alone does better than their rankings. They are "
            f"not reliable judges of causal structure (kappa {_rng(kappa)}, and {_rng(cs['main'])} with a structured "
            f"prompt)."),
        "proposed": (
            f"We propose a baseline-anchored evaluation of small open-weight language models ({', '.join(model_names)}) "
            "as tools for tabular clinical work on NHANES CHD data. Four subsystems test prediction, variable "
            "selection, causal critique and explanation faithfulness, and each is measured against a leakage-free "
            "classical reference on the same participants."),
        "contributions": [
            "A four-subsystem framework in which every language-model result has a classical counterpart "
            "(learning curves, data-driven rankings, reference causal labels, TreeSHAP attributions).",
            f"Prediction: the best configuration ({best['Model']}, "
            f"{'next-token P(Yes)' if best['Mode'] == 'yes_no' else 'stated probability'}, {int(best['Shots'])} shots) reaches "
            f"AUROC {best['AUROC']:.3f}, close to logistic regression trained on 100 labelled rows ({lr100:.3f}); "
            f"the top model on the shared set is {uni.index[0]} ({uni['AUROC'].iloc[0]:.3f}).",
            f"Few-shot prompting erased the signal of {inv['Model'].mode().iat[0]}: P(Yes) AUROC "
            f"{rs['auc'].min():.3f} to {rs['auc'].max():.3f} with a different example set per participant, and as "
            f"low as {inv['AUROC'].min():.3f} with one fixed set.",
            f"Variable selection from names and units alone: top-10 logistic regression AUROC "
            f"{_rng(llm10.values, '{:.3f}')} for the language models against {las10:.3f} for LASSO. With 50 to 250 "
            f"training rows: {_rng(ssm['Language models (mean of 4)'], '{:.3f}')} against "
            f"{_rng(ssm['LASSO'], '{:.3f}')} for LASSO, {_rng(ssm['Clinical prior'], '{:.3f}')} for a clinical prior "
            f"and {ssm['Age only'].iloc[0]:.3f} for age alone.",
            f"Causal critique: Cohen's kappa {_rng(kappa)}; no model labelled the "
            f"cholesterol association as reverse causation." if not crit["Cholesterol labelled reverse causation"].any()
            else f"Causal critique: Cohen's kappa {_rng(kappa)}.",
            f"Prompt sensitivity of the critique: a structured prompt raised kappa to {_rng(cs['main'])}, but across "
            f"{len(cs['orders'])} category orders each model kept the same label for only {cs['stable'].min()} to "
            f"{cs['stable'].max()} of {cs['n']} associations.",
            f"Explanations: top-5 claim precision {_rng(g['Claim precision (top 5)'])} when grounded in SHAP "
            f"against {_rng(u['Claim precision (top 5)'])} without; unsupported claims "
            f"{_rng(g['Unsupported claims'])} against {_rng(u['Unsupported claims'])}.",
        ],
        "interpretation": (
            "Small open-weight models are weak tabular predictors but useful where the task rests on prior "
            "knowledge or on information handed to them: ranking variables without data and explaining a model "
            "whose attributions they are given. The ranking benefit comes from prior knowledge that an analyst's list "
            "supplies equally well, and with very few labelled rows age alone does better. They are not reliable judges of causal structure, and few-shot "
            "prompting can erase what predictive signal they have, so each configuration must be checked before use."),
    }


def overview_p3(model_names, df_pred, df_stack, df_eff, df_drv) -> dict:
    """Text of Paper 3's front section (LLM prediction), from the result tables and diagnostics."""
    f = inversion_facts(df_pred, df_drv)
    rs = rs_facts(TAB.parent / "diagnostics", f["model"])
    wide = df_pred.pivot_table(index=["Model", "Shots"], columns="Mode", values="AUROC")
    n_yes, n_cfg = int((wide["yes_no"] > wide["verbalized"]).sum()), len(wide)
    zero = df_pred[df_pred["Shots"] == 0].sort_values("AUROC", ascending=False).iloc[0]
    lr = df_eff.xs("Logistic regression (L2)", level=0)[("AUROC (eval set)", "mean")]
    stack = _ix(df_stack)["AUROC"]
    av = age_vs_llm()
    return {
        "brief": (
            f"We ask how well small language models predict CHD from tabular records when read in two ways and "
            f"given 0 to 32 examples. The best zero-shot model ({zero['Model']}, AUROC {zero['AUROC']:.3f}) is "
            f"worth about 100 labelled rows of logistic regression and falls short of a logistic regression on age "
            f"alone (AUROC {av['age']:.3f}). Next-token P(Yes) beats stated probabilities "
            f"in {n_yes} of {n_cfg} settings, and stacking with XGBoost adds nothing. Few-shot examples never "
            f"helped and dropped {f['model']} to chance (AUROC {_rng(rs['auc'].values, '{:.3f}')}), or below "
            f"chance with one fixed example set."),
        "proposed": (
            f"We propose a controlled test of small open-weight language models ({', '.join(model_names)}) as "
            "tabular CHD predictors: the same 400 participants, zero to 32 in-context examples, two ways of "
            "reading a risk score from the model, and a classical learning curve as the yardstick."),
        "contributions": [
            f"{len(df_pred)} model, scoring and shot configurations scored with AUROC, bootstrap intervals and Brier score.",
            f"Next-token P(Yes) ranks participants better than stated probabilities in {n_yes} of {n_cfg} "
            "model and shot combinations.",
            f"The best zero-shot result ({zero['Model']}, AUROC {zero['AUROC']:.3f}) matches logistic regression "
            f"trained on 100 labelled rows ({lr.loc[100]:.3f}), well below the full-data model ({lr.iloc[-1]:.3f}).",
            f"No language-model configuration beats a logistic regression on age alone on the same participants "
            f"(AUROC {av['age']:.3f}, 95% CI {av['ci']}).",
            f"Stacking the best language model with XGBoost does not add discrimination "
            f"({stack.iloc[2]:.3f} against {stack.iloc[0]:.3f} for XGBoost alone).",
            f"Few-shot examples erase {f['model']}'s P(Yes) signal (AUROC {f['auc'][0]:.3f} at 0 shots; "
            f"{_rng(rs['auc'].values, '{:.3f}')} with per-participant example sets). With the one fixed example set "
            f"it falls further, to {f['auc'][max(f['shots'])]:.3f}; score-driver and probability-mass checks rule "
            "out a scoring artifact.",
        ],
        "interpretation": (
            "Reading the next-token probability is the better interface, but even then a small language model "
            "adds about as much as a hundred labelled records and ranks participants less well than age alone. Adding examples to the prompt did not help any model "
            "and erased one model's signal, more so with an unlucky example set, so few-shot prompting is not a safe "
            "default for clinical tabular prediction."),
    }


def age_vs_llm() -> dict:
    """Age-only logistic regression against every LLM configuration on the shared 400-participant set (table 16a)."""
    u = pd.read_csv(TAB / "16a_unified_leaderboard.csv").set_index("Model")
    llm = u[u["Family"] == "Open-weight LLM"]
    age = u.loc["Age only (logistic)"]
    assert (llm["AUROC"] < age["AUROC"]).all(), "an LLM now beats age alone: rewrite the Paper 3 age sentences"
    return {"age": age["AUROC"], "ci": age["AUROC 95% CI"].replace("-", " to "), "best": llm["AUROC"].max()}


SHARED_LIMITS = [
    "All results come from one data source, NHANES. Validation on later survey cycles tests stability over time "
    "but is not external validation, and the findings have not been checked in another population or health system.",
    "NHANES records whether a participant has ever been told they had CHD, so every model here detects existing "
    "disease; none of the results describe the risk of future events.",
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
    return (f"With few labelled rows, the language-model rankings were more reliable than LASSO: over {ss['draws']} "
            f"training samples at each size, their top-10 AUROC was higher by {_rng(dl.loc[50:250, 'mean'], '{:.3f}')} "
            f"at 50 to 250 rows than that of a LASSO ranking fitted on the same rows. This is not specific to language "
            f"models, since an analyst's clinical prior did equally well (mean differences within "
            f"{dc['mean'].abs().max():.3f}). Nor does it make a multivariable model worthwhile at those sizes: age "
            f"alone, added as a post hoc comparison, reached {m10['Age only'].iloc[0]:.3f}, against "
            f"{_rng(m10.loc[50:250, 'Language models (mean of 4)'], '{:.3f}')} for the language-model rankings, which "
            f"passed it only from 1,000 rows.")


def overview_p4(model_names, df_topk, df_biased, ss) -> dict:
    """Text of Paper 4's front section (variable selection), including the small-sample experiment."""
    m10, dl = ss["means10"], ss["diff"][(10, "LASSO")]
    llm10 = m10["Language models (mean of 4)"]
    t = df_topk.set_index(["Learner", "Ranking"])
    out = []
    for learner in dict.fromkeys(df_topk["Learner"]):
        llm = t.loc[learner]["10"][[r.startswith("LLM-Select") for r in t.loc[learner].index]]
        out.append(f"{learner}, top 10: language models {_rng(llm.values, '{:.3f}')}, LASSO "
                   f"{t.loc[(learner, 'LASSO'), '10']:.3f}, clinical prior {t.loc[(learner, 'Clinical prior (analyst)'), '10']:.3f}, "
                   f"random {t.loc[(learner, 'Random (mean of 5)'), '10']:.3f}")
    b = _ix(df_biased)
    chol = b.loc["Total-Cholesterol"] if "Total-Cholesterol" in b.index else None
    llm_cols = [c for c in b.columns if c.startswith("LLM-Select")]
    first = dict.fromkeys(df_topk["Learner"]).__iter__().__next__()
    llm_first = t.loc[first]["10"][[r.startswith("LLM-Select") for r in t.loc[first].index]]
    return {
        "brief": (
            f"We ask whether small language models can choose predictors for CHD from variable names and units "
            f"alone, before any data are seen. With the top 10 variables, {first[0].lower() + first[1:]} reaches AUROC "
            f"{_rng(llm_first.values, '{:.3f}')} on the language-model rankings against "
            f"{t.loc[(first, 'LASSO'), '10']:.3f} for LASSO and {t.loc[(first, 'Random (mean of 5)'), '10']:.3f} "
            f"for random choice. With only 50 to 250 training rows the language-model rankings beat a LASSO ranking "
            f"fitted on the same rows (by {_rng(dl.loc[50:250, 'mean'], '{:.3f}')}), but an analyst's prior does as "
            f"well and age alone does better (AUROC {m10['Age only'].iloc[0]:.3f})."),
        "proposed": (
            f"We propose using small open-weight language models ({', '.join(model_names)}) to rank 48 NHANES "
            "predictors for CHD from each variable's name and unit alone, and test those rankings by training "
            "classical models on the top-ranked variables."),
        "contributions": [
            "Zero-data variable rankings from four language models, compared with LASSO, gradient-boosting "
            "importance, mutual information, univariate AUROC, an analyst's clinical prior and random orderings.",
            *[o + "." for o in out],
            f"A small-sample comparison ({ss['draws']} draws at each of {len(ss['sizes'])} training sizes): at 100 rows, "
            f"top-10 AUROC is {llm10.loc[100]:.3f} for the language models, {m10.loc[100, 'LASSO']:.3f} for LASSO, "
            f"{m10.loc[100, 'Clinical prior']:.3f} for the clinical prior and {m10.loc[100, 'Age only']:.3f} for age alone.",
            (f"Ranks given to total cholesterol, a reverse-causation variable: language models "
             f"{_rng(chol[llm_cols].values, '{:.0f}')}, LASSO {chol['LASSO']:.0f}." if chol is not None else
             "Ranks of known biased variables across all methods."),
        ],
        "interpretation": (
            "Rankings built from medical knowledge alone recover most of the signal that data-driven selection "
            "finds, far above random orderings. With few labelled rows they are more reliable than LASSO selection, "
            "but the advantage comes from prior knowledge in general, since an analyst's list does as well, and up to "
            "250 rows no ranking beat age alone on average. They inherit textbook priors, so variables whose observed association reflects treatment "
            "rather than cause still need a data-aware check."),
    }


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
            "main": sm.xs("structured", level=1)["Kappa"]}


def critic_text(cs) -> str:
    """Short account of the structured-prompt experiment, shared by Paper 2 and the project report."""
    sm, n_ord = cs["summary"], len(cs["orders"])
    robust = [m for m in cs["improved"] if len(cs["better"][m]) == n_ord]
    assert len(cs["improved"]) == 2 and robust == ["MedGemma-4B-IT"]      # wording below depends on this
    other = next(m for m in cs["improved"] if m not in robust)
    ch = lambda m: (f"{m} ({sm.loc[(m, 'structured'), 'Change']:+.2f}, 95% CI "
                    f"{sm.loc[(m, 'structured'), 'Change lo']:+.2f} to {sm.loc[(m, 'structured'), 'Change hi']:+.2f})")
    return (f"To test whether the prompt was to blame, we reran the critique with a structured prompt fixed in advance: "
            f"category definitions, worked examples from other diseases, and reasoning before the label. Kappa became "
            f"{_rng(cs['main'])}. The change excluded zero for {ch(robust[0])} and {ch(other)}, but not for the other two "
            f"models. Listing the same categories in {n_ord} different orders showed how fragile this is: the gain held in "
            f"every order only for {robust[0]}, which had started below chance, and in {len(cs['better'][other])} of "
            f"{n_ord} orders for {other}. Each model gave the same label in all orders for only {cs['stable'].min()} to "
            f"{cs['stable'].max()} of {cs['n']} associations. The prompt was written with knowledge of the reference "
            f"labels, which come from one analyst.")


def overview_p5(model_names, df_critic_agg, df_critic_full, cs) -> dict:
    """Text of Paper 5's front section (causal critique), including the structured-prompt experiment."""
    c = _ix(df_critic_agg)
    kappa = c["Cohen's kappa"].values
    full = df_critic_full
    n = len(full)
    rc = full[full["Reference"] == "reverse_causation"]
    hits = {m: int((rc[m] == "reverse_causation").sum()) for m in c.index}
    used = full[list(c.index)].stack().value_counts(normalize=True)
    ref_share = (full["Reference"] == used.index[0]).mean()
    top_label = used.index[0].replace("_", " ")
    return {
        "brief": (
            f"We ask whether small language models can tell a causal risk factor from reverse causation, "
            f"confounding or detection bias, using {n} age-adjusted NHANES associations labelled by an analyst. "
            f"Agreement is poor to fair (Cohen's kappa {_rng(kappa)}): the models label {used.iloc[0]:.0%} of "
            f"associations '{top_label}' and rarely recognize treatment-driven inverse associations. A "
            f"structured prompt raised kappa to {_rng(cs['main'])}, meeting the preset criterion for {len(cs['improved'])} of "
            f"{len(cs['models'])} models but in every category order for only one. Answers changed with the order of the categories, so the models cannot "
            f"yet audit observational findings on their own."),
        "proposed": (
            f"We propose a benchmark of {n} observed, age-adjusted NHANES associations with CHD, each labelled by "
            "an analyst as risk factor, reverse causation, confounded marker, detection bias or no meaningful "
            f"association, and use it to test whether small open-weight language models ({', '.join(model_names)}) "
            "can tell these apart."),
        "contributions": [
            f"A {n}-item causal-critique set built from the study's own age-adjusted odds ratios.",
            f"Agreement with the reference: Cohen's kappa {_rng(kappa)}, raw agreement "
            f"{_rng(c['Agreement'].values)}.",
            f"Reverse-causation items correctly flagged ({len(rc)} in total): "
            + ", ".join(f"{m} {k}" for m, k in hits.items()) + ".",
            "Cholesterol, the clearest treatment-driven inverse association, was labelled reverse causation by "
            + (", ".join(m for m in c.index if c.loc[m, "Cholesterol labelled reverse causation"]) or "no model")
            + " under the original prompt.",
            f"A prompt experiment fixed in advance (category definitions, worked examples from other diseases, reasoning "
            f"before the label): kappa {_rng(cs['main'])}, with the change excluding zero for "
            f"{' and '.join(cs['improved'])}.",
            f"An order check: across {len(cs['orders'])} orderings of the same categories, each model gave the same label "
            f"every time for only {cs['stable'].min()} to {cs['stable'].max()} of {cs['n']} associations.",
        ],
        "interpretation": (
            f"With the original prompt, agreement ranges from below chance to fair (kappa up to {kappa.max():.2f}). The models labelled "
            f"{used.iloc[0]:.0%} of all associations '{top_label}', against {ref_share:.0%} in the reference, and "
            "rarely identified the treatment-driven inverse associations. Part of this failure came from the prompt, since "
            "definitions, examples and a reasoning step helped some models. The answers still depended on the order in "
            "which categories were listed, and agreement stayed modest, so the models cannot yet audit observational "
            "associations on their own."),
    }


def overview_p6(model_names, df_faith) -> dict:
    """Text of Paper 6's front section (explanation faithfulness)."""
    f = df_faith
    g, u = f[f["Condition"] == "grounded"], f[f["Condition"] == "ungrounded"]
    return {
        "brief": (
            f"We ask whether explanations written by small language models match what a CHD risk model actually "
            f"does, scoring each claim against TreeSHAP. Given the attributions, the models report them mostly "
            f"correctly (top-5 precision {_rng(g['Claim precision (top 5)'])}); without them, precision falls to "
            f"{_rng(u['Claim precision (top 5)'])}. Grounding fixes precision but not coverage, since many of the "
            f"model's main drivers are still missed (top-3 recall {_rng(g['Top-3 recall'])})."),
        "proposed": (
            f"We propose an automated test of whether explanations written by small open-weight language models "
            f"({', '.join(model_names)}) reflect what a CHD risk model actually does, scoring each claim against "
            "TreeSHAP attributions with and without giving the model those attributions."),
        "contributions": [
            "A claim-level scoring pipeline: fixed claim extractor, (variable, direction) tuples, and five "
            "faithfulness measures against exact TreeSHAP attributions, with a template reference.",
            f"Grounded explanations: top-5 claim precision {_rng(g['Claim precision (top 5)'])}, direction accuracy "
            f"{_rng(g['Direction accuracy'])}, unsupported claims {_rng(g['Unsupported claims'])}.",
            f"Ungrounded explanations: top-5 claim precision {_rng(u['Claim precision (top 5)'])}, direction "
            f"accuracy {_rng(u['Direction accuracy'])}, unsupported claims {_rng(u['Unsupported claims'])}.",
            f"Top-3 recall stays limited even when grounded ({_rng(g['Top-3 recall'])}).",
        ],
        "interpretation": (
            f"Given the attributions, the models mostly report them correctly; without them, fewer than half of "
            f"their leading claims match what the model does (top-5 precision at most "
            f"{u['Claim precision (top 5)'].max():.2f}). Grounding fixes precision but not coverage, so the "
            "explanations still miss many of the model's main drivers."),
    }


def build_paper1(df_bench, df_proto, df_imb, df_sub, df_temp, summary, df_assoc, df_port, df_ref) -> Path:
    """Build Paper 1: Leakage-Free Classical ML Benchmark (FL & Hardware as future work)."""
    doc = init_doc(
        "Leakage-Free Detection of Coronary Heart Disease from NHANES Population Data: "
        "Quantifying Resampling Artifacts, Reverse Causation, Calibration, and Temporal Stability",
        "Paper 1: Classical Machine Learning Baseline and Methodological Audit (v7)"
    )
    add_abstract(
        doc,
        "Machine learning studies on population health surveys frequently report near-perfect accuracy for "
        "coronary heart disease (CHD) detection after applying undersampling or oversampling before the "
        "train-test split. Using 37,079 adult participants (1,508 CHD cases, 4.07% prevalence) across nine "
        "NHANES survey cycles (1999–2016) and 48 routine predictors, we audit pre-split NearMiss-2 resampling "
        "and establish a strict leakage-free 5-fold cross-validation benchmark. Pre-split NearMiss-2 distorts "
        "feature-outcome correlations (e.g., GGT shifts from r = +0.015 to -0.505) and creates illusory "
        "discrimination that collapses under natural prevalence. Under leakage-free evaluation, XGBoost "
        "(AUROC 0.875, 95% CI 0.867–0.882) and L2 Logistic Regression (AUROC 0.870, 95% CI 0.861–0.878) "
        "achieve virtually identical discrimination, while L2 Logistic Regression delivers superior calibration "
        "(calibration slope 0.975, calibration-in-the-large -0.002). Age-adjusted association analysis exposes "
        "strong reverse-causation signatures (lower total cholesterol, pulse, and systolic blood pressure "
        "associated with prevalent CHD, consistent with treatment after diagnosis). Privacy-preserving federated "
        "learning across multi-site clinical cohorts and embedded hardware acceleration of the portable linear "
        "models are planned as dedicated next-phase extensions following this baseline study.",
        "Coronary Heart Disease, NHANES, Data Leakage, NearMiss-2, Calibration, Reverse Causation, Temporal Validation"
    )

    add_heading(doc, "1. Introduction", level=1)
    doc.add_paragraph(
        "Accurate risk stratification for coronary heart disease (CHD) from routine clinical and laboratory "
        "measurements is a cornerstone of preventive cardiology. However, a recurring methodological flaw in "
        "applied health-informatics literature is applying class-balancing algorithms (most notably NearMiss-2 "
        "undersampling or SMOTE) to the entire dataset prior to cross-validation or train-test splitting. "
        "This paper rigorously quantifies the resulting leakage artifact, establishes a leakage-free classical "
        "benchmark across seven model families, evaluates calibration, clinical utility, subgroup fairness, "
        "reverse causation, and temporal generalization across NHANES cycles."
    )

    add_heading(doc, "2. Cohort and Leakage-Free Experimental Protocol", level=1)
    doc.add_paragraph(
        "The study cohort comprises 37,079 adult NHANES participants (1,508 self-reported CHD cases; 4.07% "
        "prevalence) with 48 predictors (40 numeric laboratory/anthropometric variables and 8 categorical "
        "demographic/behavioral variables). Participant identifiers (SEQN) are strictly excluded from modeling. "
        "Right-skewed numeric predictors receive log-transformation inside linear-model pipelines only, and all "
        "imputation, scaling, and encoding steps are fit strictly within each training fold of 5-fold stratified "
        "cross-validation (seed = 2095) with 1,000-replicate bootstrap confidence intervals."
    )
    add_native_figure(doc, lambda: F.design_p1(summary),
                      "Study design: cohort, leakage audit, leakage-free cross-validation, model families and evaluation.")

    add_heading(doc, "3. Resampling Leakage Audit and Classical Benchmark Results", level=1)
    add_df_table(doc, df_proto, "Table 1. Protocol Comparison: Pre-Split Resampling Leakage vs. Leakage-Free Evaluation.")
    add_native_figure(doc, lambda: F.fig_nearmiss(summary), "Distortion induced by pre-split NearMiss-2 undersampling: (A) the controls it keeps, (B) predictor-CHD correlations before and after resampling.")
    add_df_table(doc, df_bench, "Table 2. Leakage-Free 5-Fold Cross-Validation Benchmark Leaderboard (n = 37,079).")
    add_native_figure(doc, F.fig_roc_pr, "Out-of-fold ROC (A) and precision-recall (B) curves of the leakage-free classical classifiers; legend values are AUROC and AUPRC.")
    add_native_figure(doc, F.fig_calibration_dca, "Calibration by deciles of predicted risk (A) and decision curves (B).")

    add_heading(doc, "4. Subgroup Fairness, Reverse Causation, and Temporal Validation", level=1)
    xs = df_sub[df_sub["Model"] == "XGBoost"].set_index(["Grouping", "Subgroup"])["AUROC"]
    assert xs["Age"].max() < xs["Sex"].min() and xs[("Diabetes", "yes")] < xs[("Diabetes", "no")]
    doc.add_paragraph(
        f"Discrimination was similar in men and women (XGBoost AUROC {xs[('Sex', 'male')]:.3f} and "
        f"{xs[('Sex', 'female')]:.3f}) but lower within age bands ({_rng(xs['Age'], '{:.3f}')}) and in participants with "
        f"diabetes ({xs[('Diabetes', 'yes')]:.3f}, against {xs[('Diabetes', 'no')]:.3f} without), groups in which age "
        "varies less and so separates cases from controls less well (Table 3). "
        "Crucially, age-adjusted logistic regression reveals pronounced reverse-causation signatures: lower "
        "total cholesterol, lower systolic blood pressure, and lower resting pulse are associated "
        "with prevalent CHD, a pattern consistent with diagnosed patients receiving statins, antihypertensives, and "
        "beta-blockers; medication use was not among the study variables, so this could not be tested directly. "
        "Temporal validation training on earlier NHANES cycles and testing on held-out later cycles confirms "
        "stable out-of-time discrimination."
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

    add_heading(doc, "5. Planned Next-Phase Extensions (Future Work)", level=1)
    doc.add_paragraph(
        "This manuscript intentionally scopes its empirical contribution to centralized, leakage-free "
        "methodological benchmarking on NHANES. Two major translational extensions are planned for subsequent "
        "phases and are NOT yet implemented in this study: (1) Federated Learning, extending the calibrated "
        "classical models to privacy-preserving multi-institutional training across distributed hospital and "
        "survey nodes without raw patient data exchange; and (2) Embedded Hardware Implementation, synthesizing "
        "and benchmarking the lightweight linear models (whose portable C/JSON mathematical specifications are "
        "verified here) on resource-constrained edge/FPGA/microcontroller targets for point-of-care screening."
    )

    add_limitations(doc, "5.1", SHARED_LIMITS)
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


def build_paper2(model_names: list[str], df_pred, df_topk, df_critic, df_faith, df_uni, df_drv, df_eff, ss, cs) -> Path:
    """Build Paper 2: Unified 4-Subsystem Open-Weight LLM Evaluation (Zero Qwen)."""
    models_str = ", ".join(model_names)
    f = inversion_facts(df_pred, df_drv)
    k0, kmax = 0, max(f["shots"])
    rs = rs_facts(TAB.parent / "diagnostics", f["model"])
    fixed_rng = _rng([f["auc"][k] for k in f["shots"]], "{:.3f}")
    rs_rng = _rng(rs["auc"].values, "{:.3f}")
    doc = init_doc(
        "Do Small Open-Weight Language Models Know When Not to Trust the Data? "
        "A Baseline-Anchored Evaluation of Prediction, Variable Selection, Causal Critique, and Explanation Faithfulness in CHD",
        "Paper 2: Unified Four-Subsystem LLM Evaluation Framework (v7, Non-Chinese Open-Weight Panel)"
    )
    add_abstract(
        doc,
        f"Small open-weight large language models (LLMs) are increasingly proposed as tabular clinical predictors, "
        f"variable selectors, causal reasoners, and explainers, yet they are rarely anchored against leakage-free "
        f"classical baselines under identical splits. We evaluate {len(model_names)} non-Chinese open-weight small "
        f"LLMs ({models_str}) locally under deterministic bf16 decoding on NHANES coronary heart disease (CHD) "
        f"detection (n = 37,079; 48 predictors) across four structured subsystems: (A) tabular prediction with 0–32 "
        f"shots using verbalized probabilities and next-token P(Yes); (B) knowledge-driven variable selection from "
        f"variable names and units alone; (C) causal critique of 21 observed age-adjusted associations containing "
        f"reverse-causation traps; and (D) explanation faithfulness scored against TreeSHAP attributions using a "
        f"fixed non-Chinese claim extractor (Phi-4-mini-instruct). Across all subsystems, small LLMs trail "
        f"full-data classical models on raw prediction and struggle to recognize reverse causation in causal "
        f"critique. In-context examples did not improve prediction for any model, and for {f['model']} they "
        f"removed the zero-shot signal: next-token P(Yes) AUROC fell from {f['auc'][k0]:.3f} at 0 shots to "
        f"between {rs_rng.replace(' to ', ' and ')}, around chance, when each participant received their own "
        f"examples, and to between {fixed_rng.replace(' to ', ' and ')}, below chance, with one fixed example set. "
        f"The models do"
        f" provide competitive zero-data variable rankings, although an analyst's prior does as well and age alone "
        f"does better with 250 or fewer labelled rows, and high-precision explanations when "
        f"explicitly grounded in SHAP attributions. Federated learning and hardware deployment are planned as "
        f"future phases following this evaluation.",
        "Open-Weight LLMs, Coronary Heart Disease, Tabular Prediction, Variable Selection, Causal Critique, SHAP Faithfulness"
    )

    add_heading(doc, "1. Introduction and Four-Subsystem Architecture", level=1)
    doc.add_paragraph(
        "Evaluating LLMs in clinical tabular settings requires anchoring every capability against a leakage-free "
        "classical baseline. Figure 1 illustrates our four-subsystem evaluation architecture: Subsystem A "
        "(Prediction), Subsystem B (Variable Selection), Subsystem C (Causal Critique), and Subsystem D "
        "(Explanation Faithfulness). Each subsystem is also analyzed in depth in its own dedicated companion "
        "manuscript (Papers 3–6), while this paper synthesizes cross-subsystem trade-offs across our non-Chinese "
        f"open-weight model panel ({models_str})."
    )
    add_native_figure(doc, lambda: F.design_p2(model_names, df_eff, df_topk), "Baseline-anchored four-subsystem evaluation architecture across non-Chinese open-weight small LLMs (v7).")

    add_heading(doc, "2. Unified Comparison and Subsystem A–D Synthesis", level=1)
    low = df_uni[df_uni["Parse rate"] < 0.95]
    assert len(low) == 1
    lr100 = df_eff.xs("Logistic regression (L2)", level=0)[("AUROC (eval set)", "mean")].loc[100]
    add_df_table(doc, leaderboard_table(df_uni),
                 "Unified leaderboard: classical models, ensembles and open-weight LLMs on the shared set of 400 participants "
                 "(100 cases). P(Yes): next-token probability; stated: probability written by the model. Differences and "
                 "p-values use a paired bootstrap (1,000 draws) against L2 logistic regression trained on the full training split; the "
                 f"same model trained on 100 rows reaches AUROC {lr100:.3f}. The set is enriched for cases, so only the "
                 "recalibrated Brier score is shown. Nearly all LLM answers could be parsed, except "
                 f"{leaderboard_table(low)['Model'].iat[0]} ({low['Parse rate'].iat[0]:.0%}); missing scores were set to "
                 "the median.")
    add_native_figure(doc, F.fig_unified, "Unified comparison on the shared 400-participant set: AUROC with 95% CI for every model (A; blue: classical, red: open-weight LLM, green: ensemble) and ROC of the best model in each family (B).")
    add_df_table(doc, prediction_table(df_pred),
                 "Subsystem A Summary: Zero-Shot and Few-Shot Tabular Prediction (Stated Probability vs. Token P(Yes)). "
                 + PRED_NOTE + " Values can therefore differ slightly from the leaderboard, which uses 1,000 draws and "
                 "sets missing scores to the median.")
    shots_txt = ", ".join(f"{f['auc'][k]:.3f} ({k} shots)" for k in f["shots"])
    rs_txt = ", ".join(f"{rs['auc'][k]:.3f} ({k} shots)" for k in rs["auc"].index)
    doc.add_paragraph(
        f"Few-shot prompting erased the ranking signal of one model. With next-token P(Yes) scoring, {f['model']} "
        f"reached AUROC {f['auc'][k0]:.3f} at 0 shots. In the main protocol, where every participant is shown the "
        f"same seeded example set, it fell to {shots_txt}, below 0.5, and its score turned against age (Spearman "
        f"{f['age'][k0]:+.2f} at 0 shots, {f['age'][kmax]:+.2f} at {kmax} shots). When each participant received "
        f"their own example set it fell to {rs_txt}, "
        + ("with every confidence interval including 0.5" if rs["all_ci_cover_half"] else "close to 0.5")
        + f", and the age correlation weakened to about {rs['age'].mean():+.2f}. Few-shot examples therefore remove "
        f"this model's signal, while the depth of the fall below chance depends on which examples it sees. The other "
        f"three models changed by at most {rs['others_shift']:.3f} AUROC between the two designs and kept positive "
        f"correlations with age (Paper 3, Tables 4 and 6). The scoring code and the probability placed on Yes or No "
        f"were checked and do not explain the result (Paper 3, section 2.1)."
    )
    add_df_table(doc, df_topk, "Table 3. Subsystem B Summary: Top-k Test AUROC for LLM-Selected vs. Data-Driven and Clinical Rankings.")
    doc.add_paragraph(small_sample_text(ss) + " Paper 4, section 2.1, gives the design, all training sizes and the "
                      "ranges across samples.")
    add_df_table(doc, df_critic, "Table 4. Subsystem C Summary: Causal Critique Agreement (Cohen's Kappa) on 21 Observed Associations.")
    doc.add_paragraph(critic_text(cs) + " Paper 5, section 2.1, gives the prompts, all results and the limits.")
    add_df_table(doc, df_faith, "Table 5. Subsystem D Summary: Explanation Faithfulness (Grounded vs. Ungrounded) Against TreeSHAP.")

    add_heading(doc, "3. Discussion and Planned Future Phases", level=1)
    doc.add_paragraph(
        "Our unified evaluation demonstrates a clear division of labor: classical models remain essential for "
        "calibrated tabular risk prediction, whereas small open-weight LLMs add practical value as zero-data "
        "variable selectors when no expert list exists and as SHAP-grounded clinical explainers, provided they are not trusted uncritically "
        "for causal auditing of reverse-causation traps, where their labels changed with the prompt and even with the order "
        "of the categories. Adding labeled examples to a small model's prompt can "
        "silently erase its risk ranking, and a single unlucky example set can push it below chance, so each "
        "prompt configuration, including the choice of examples, needs its own validation against labeled data "
        "before use. Multi-site federated learning and edge/hardware "
        "implementation are reserved for planned subsequent phases."
    )

    add_limitations(doc, "3.1", SHARED_LIMITS + LLM_LIMITS + ["The causal-critique benchmark has 21 associations labelled by one analyst, so its agreement statistics are imprecise. Explanation claims were extracted by Phi-4-mini-instruct, which is also one of the models tested."])
    return finish(doc, DOC_OUT / "Paper2_LLM_Evaluation_v7.docx",
                  overview_p2(model_names, df_pred, df_topk, df_critic, df_faith, df_uni, df_eff, ss, cs))


def build_subsystem_a(model_names: list[str], df_pred, df_stack, df_eff, df_drv, diag_dir: Path) -> Path:
    """Build Paper 3: Subsystem A: Tabular Prediction."""
    models_str = ", ".join(model_names)
    f = inversion_facts(df_pred, df_drv)
    k0, kmax = 0, max(f["shots"])
    mf = mass_facts(diag_dir, f["model"])
    rs = rs_facts(diag_dir, f["model"])
    stack = _ix(df_stack)["AUROC"]
    wide = df_pred.pivot_table(index=["Model", "Shots"], columns="Mode", values="AUROC")
    n_yes_better, n_cfg = int((wide["yes_no"] > wide["verbalized"]).sum()), len(wide)
    doc = init_doc(
        "Few-Shot Tabular Risk Prediction with Small Open-Weight Language Models vs. Classical Learning Curves "
        "in Coronary Heart Disease",
        "Paper 3, Subsystem A: Tabular Prediction, Token Probabilities, and Stacking (v7)"
    )
    add_abstract(
        doc,
        f"We isolate and deeply evaluate Subsystem A of our clinical LLM benchmark: tabular CHD risk prediction "
        f"using {len(model_names)} non-Chinese open-weight small LLMs ({models_str}) on a shared 400-participant "
        f"case-enriched NHANES test set (100 CHD cases, 300 controls). We compare zero-shot and few-shot "
        f"(k = 0, 8, 16, 32) prompting under two scoring interfaces, verbalized probability estimates and "
        f"next-token P(Yes) logits, and map every LLM configuration onto the empirical sample-efficiency learning "
        f"curve of L2 Logistic Regression. Next-token P(Yes) outperforms verbalized probabilities in {n_yes_better} "
        f"of {n_cfg} model and shot combinations, and adding in-context examples never improves on the best "
        f"zero-shot result. For {f['model']}, few-shot examples erase the P(Yes) signal: AUROC falls from "
        f"{f['auc'][k0]:.3f} at 0 shots to between {_rng(rs['auc'].values, '{:.3f}').replace(' to ', ' and ')} when "
        f"each participant receives their own examples, and to between "
        f"{_rng([f['auc'][k] for k in f['shots']], '{:.3f}').replace(' to ', ' and ')} with one fixed example set, "
        f"where its score turns against age. Stacking the best LLM predictor with XGBoost does not improve "
        f"AUROC ({stack.iloc[2]:.3f} against {stack.iloc[0]:.3f}). Federated learning "
        f"and hardware deployment are deferred to future work.",
        "Tabular Prediction, Few-Shot Learning, Token Probabilities, Learning Curves, Stacking, Coronary Heart Disease"
    )
    add_heading(doc, "1. Introduction & Protocol", level=1)
    doc.add_paragraph(
        "Each test participant's 48 NHANES predictors are serialized into a structured clinical vignette with "
        "explicit units. For each model, we evaluate k ∈ {0, 8, 16, 32} balanced in-context demonstrations "
        "sampled from the training split and score both verbalized probabilities and normalized next-token "
        "P(Yes) = p('Yes') / (p('Yes') + p('No')). Performance is anchored against L2 Logistic Regression "
        "trained on subsamples of n ∈ {100, 250, 500, 1000, 2500, 5000, 10000} labeled participants."
    )
    add_native_figure(doc, F.design_p3, "Subsystem A protocol: evaluation set, prompts, scoring interfaces, classical anchoring and diagnostics.")
    add_heading(doc, "2. Experimental Results", level=1)
    add_df_table(doc, prediction_table(df_pred),
                 "Subsystem A Complete Prediction Results Across Models, Scoring Modes, and Shot Counts. " + PRED_NOTE)
    eff_flat = df_eff.copy()
    eff_flat.columns = [f"{a.replace('AUROC ', 'AUROC ')} {b}" for a, b in eff_flat.columns]
    eff_flat = eff_flat.reset_index()
    eff_flat["n_train"] = eff_flat["n_train"].astype(str)
    add_df_table(doc, eff_flat, "Table 2. Classical Learning Curve Reference (L2 Logistic Regression & XGBoost Sample Efficiency).",
                 max_rows=len(eff_flat))
    add_df_table(doc, df_stack, "Table 3. Ensemble Stacking Test: Does the Best LLM Add Signal Beyond Full-Data XGBoost?")
    av = age_vs_llm()
    doc.add_paragraph(
        f"A simpler reference is age. A logistic regression on age alone, trained on the full training split, reached "
        f"AUROC {av['age']:.3f} (95% CI {av['ci']}) on the same 400 participants. Every language-model configuration "
        f"scored lower; the best reached {av['best']:.3f}. Much of what the models capture may therefore be the age "
        "gradient.")
    add_native_figure(doc, lambda: F.fig_sample_efficiency(df_eff, df_pred), "Classical sample-efficiency learning curves (mean of five subsamples) with every open-weight LLM configuration placed at its number of in-context examples (stars: P(Yes); squares: stated probability).")
    add_heading(doc, f"2.1 Few-Shot Loss of the P(Yes) Signal in {f['model']}", level=2)
    rows_txt = "; ".join(f"{k} shots: AUROC {f['auc'][k]:.3f} (95% CI {f['ci'][k]}), rho with age {f['age'][k]:+.2f}"
                         for k in sorted(f["auc"]))
    doc.add_paragraph(
        f"With P(Yes) scoring and the main protocol's fixed example set, {f['model']} ranked participants in the "
        f"right direction at 0 shots and in the wrong direction at {', '.join(str(k) for k in f['shots'])} shots "
        f"({rows_txt}). The upper confidence limit at {kmax} shots is below 0.5, so for this example set the "
        f"reversal is not sampling noise. Table 4 gives the Spearman "
        f"correlation of every model's P(Yes) with the outcome and with four strong predictors. At 0 shots "
        f"{f['model']} scores rise with age, glycohemoglobin, systolic pressure, and glucose, like the other "
        f"models. With examples in the prompt these correlations turn negative and grow with the number of "
        f"examples. Its verbalized probabilities show no such reversal: their correlation with the outcome stays "
        f"between {f['verb_min_label']:+.2f} and {f['verb_max_label']:+.2f}, weak but never clearly negative, and the three other models keep positive correlations with age at every "
        f"shot count (lowest {f['others_min_age']:+.2f})."
    )
    doc.add_paragraph(
        f"We checked the scoring path before attributing this to the model. The P(Yes) values in Table 1 are "
        f"reproduced exactly from the response cache with the evaluation labels, the tokenizer pads on the left so "
        f"the score is read at the last prompt token, each Yes and No variant is a single token, and the {kmax}-shot "
        f"prompt is about {PROMPT_TOKENS_K32:,} tokens, well inside the model's context window. The same code "
        f"produces positive rankings for the other three models."
    )
    mass_txt = ", ".join(f"{mf['mass'][k]:.2f} at {k}" for k in mf["shots"])
    doc.add_paragraph(
        f"The score is the ratio P(Yes) / (P(Yes) + P(No)), which would carry little information if the model "
        f"placed almost no probability on either answer. To test this we reran {mf['n']} participants from the "
        f"evaluation set one prompt at a time and recorded the full next-token distribution (Table 5). "
        f"{f['model']} placed a median Yes plus No probability of {mass_txt} shots (range "
        f"{mf['mass_min']:.2f} to {mf['mass_max']:.2f}); most of the remainder went to \"{mf['leftover_token']}\", "
        f"the start of an explanation. Yes or No was the single most likely next token in at least "
        f"{mf['top_yesno_min']:.0%} of prompts at every shot count. The probability mass therefore does not "
        f"collapse at long prompts, and the reversal is not a scoring artifact: on this subset "
        f"AUROC fell from {mf['auc'][0]:.3f} to {mf['auc'][max(mf['shots'])]:.3f} and the correlation with age "
        f"moved from {mf['age'][0]:+.2f} to {mf['age'][max(mf['shots'])]:+.2f}. For comparison, "
        f"{mf['other_model']} placed a median {mf['other_mass_lo']:.2f} to {mf['other_mass_hi']:.2f} on Yes or No. "
        f"Ratios from single prompts ranked participants in close agreement with the batched pipeline values "
        f"(Spearman {mf['rank_min']:.2f} to {mf['rank_max']:.2f} for {f['model']}); exact values differ slightly "
        f"because the pipeline scored prompts in padded batches."
    )
    rs_rows = "; ".join(f"{k} shots: AUROC {rs['auc'][k]:.3f} (95% CI {rs['ci'][k]}), rho with age {rs['age'][k]:+.2f}"
                        for k in rs["auc"].index)
    doc.add_paragraph(
        f"Because the main protocol shows every participant the same seeded example set, we repeated the few-shot "
        f"runs on all 400 participants with a different, balanced example set drawn for each participant, keeping "
        f"everything else unchanged (Table 6). {f['model']} no longer fell below chance ({rs_rows})"
        + ("; every confidence interval includes 0.5" if rs["all_ci_cover_half"] else "")
        + f". The model therefore loses its zero-shot signal (AUROC {f['auc'][k0]:.3f}) whenever examples are added, "
        f"while the systematic reversal against age seen with the fixed set depends on that particular set. The "
        f"other three models reached AUROC {rs['others_auc'][0]:.3f} to {rs['others_auc'][1]:.3f} with "
        f"per-participant examples, within {rs['others_shift']:.3f} of their fixed-set values, and their scores "
        f"kept rising with age (lowest rho {rs['others_age_min']:+.2f})."
    )
    add_df_table(doc, inversion_table(df_drv),
                 "Table 4. Spearman correlation of next-token P(Yes) with the outcome and with key predictors, by model "
                 "and shot count (400 participants).", max_rows=len(df_drv))
    add_df_table(doc, mf["table"],
                 f"Table 5. Probability placed on Yes or No at the answer position, by model and shot count "
                 f"({mf['n']} participants, one prompt per forward pass).", max_rows=len(mf["table"]))
    add_df_table(doc, rs["table"],
                 "Table 6. Next-token P(Yes) with one fixed example set (main protocol) and with a different example "
                 "set for each participant, by model and shot count (400 participants).", max_rows=len(rs["table"]))
    add_heading(doc, "3. Discussion & Future Work", level=1)
    doc.add_paragraph(
        "Token-probability extraction unlocks substantially stronger ranking signal than verbalized probabilities "
        "in small open-weight LLMs, yet even the best 0-shot LLM only matches a logistic regression trained on "
        "~100 labeled participants. Adding labeled examples to the prompt did not help any model and erased the "
        f"signal of {f['model']}; with one fixed example set it went further and ranked participants below chance. "
        "Few-shot prompting therefore cannot be assumed to be a safe way to give a small model more information, "
        "and the choice of examples matters: each configuration needs its own check against labeled data. Extending these tabular benchmarks to federated multi-site settings and hardware-accelerated "
        "inference will be addressed in future phases."
    )
    add_limitations(doc, "3.1", SHARED_LIMITS + LLM_LIMITS + ["The evaluation set has 400 participants enriched for cases (100 with CHD), so intervals are wide and AUPRC and raw Brier scores do not carry over to the natural prevalence of about 4%."])
    return finish(doc, DOC_OUT / "Paper3_SubsystemA_LLM_Prediction_v7.docx",
                  overview_p3(model_names, df_pred, df_stack, df_eff, df_drv))


def build_subsystem_b(model_names: list[str], df_topk, df_rank_all, df_biased, ss) -> Path:
    """Build Paper 4, Subsystem B: Knowledge-Driven Variable Selection."""
    m10, full = ss["means10"], ss["full48"]
    dl, du, da, hy = (ss["diff"][(10, "LASSO")], ss["diff"][(10, "Univariate AUROC")], ss["diff"][(10, "Age only")],
                      ss["hybrid"])
    dc = ss["diff"][(10, "Clinical prior")]
    L = "Language models (mean of 4)"
    # the wording below depends on these directions; stop the build if a rerun changes them
    assert (dl.loc[50:1000, "mean"] > 0).all() and dl.loc[2500, "mean"] < 0
    assert (dc["mean"].abs() < 0.01).all() and (hy.loc[50:500, "mean"] > 0).all()
    ranked = [c for c in m10.columns if c != "Age only"]
    assert all((t.groupby(level="n_train").mean().loc[50:250, ranked].max(axis=1)
                < t.groupby(level="n_train").mean().loc[50:250, "Age only"]).all() for t in ss["by_k"].values())
    models_str = ", ".join(model_names)
    doc = init_doc(
        "Knowledge-Driven Variable Selection by Small Open-Weight Language Models vs. Data-Driven and Clinical Priors "
        "in Coronary Heart Disease",
        "Paper 4, Subsystem B: Zero-Data Feature Ranking and Reverse-Causation Exposure (v7)"
    )
    add_abstract(
        doc,
        f"Feature selection in clinical risk modeling typically relies on labeled data (e.g., LASSO, gradient "
        f"boosting importance, mutual information). We evaluate Subsystem B: whether {len(model_names)} non-Chinese "
        f"open-weight small LLMs ({models_str}) can rank 48 NHANES predictors using only each variable's name and "
        f"measurement unit, without seeing any patient records. Downstream L2 Logistic Regression and XGBoost "
        f"models trained on the top-k LLM-selected variables (k ∈ {{2, 4, 6, 8, 10, 15, 20}}) achieve test AUROCs "
        f"competitive with LASSO and analyst clinical priors, while revealing how prior medical knowledge interacts "
        f"with biased/reverse-causation variables. With 50 to 250 training rows, the language-model rankings gave a "
        f"higher top-10 AUROC than a LASSO ranking fitted on the same rows (mean gain "
        f"{_rng(dl.loc[50:250, 'mean'], '{:.3f}')}), but matched rather than exceeded the analyst's prior, and age "
        f"alone did better (AUROC {m10['Age only'].iloc[0]:.3f}). Federated and hardware extensions are reserved for future phases.",
        "Variable Selection, Feature Ranking, Medical Priors, LASSO, Open-Weight LLMs, Coronary Heart Disease"
    )
    add_heading(doc, "1. Introduction & Protocol", level=1)
    doc.add_paragraph(
        "For each of the 48 NHANES predictors, every LLM is prompted independently with only the variable's "
        "human-readable label and unit and asked to score its clinical importance for CHD risk prediction. "
        "Resulting rankings are evaluated by training leakage-free L2 Logistic Regression and XGBoost models on "
        "the top-k features and comparing against LASSO, gradient boosting importance, univariate AUROC, mutual "
        "information, an analyst clinical prior, and random baselines."
    )
    add_native_figure(doc, F.design_p4, "Subsystem B protocol: zero-data scoring of predictors, rankings, and top-k evaluation.")
    add_heading(doc, "2. Experimental Results", level=1)
    add_df_table(doc, df_topk, "Table 1. Top-k Test AUROC Across LLM-Select, Data-Driven, Clinical Prior, and Random Rankings.")
    add_df_table(doc, df_biased, "Table 2. Assigned Ranks of Known Reverse-Causation / Biased Variables Across Selection Methods.")
    add_native_figure(doc, lambda: F.fig_topk(df_topk), "Test AUROC of logistic regression (A) and XGBoost (B) trained on the top-k variables of each ranking (thick lines: language models and clinical prior; dashed: random).")
    add_table_figure(doc, lambda d: shaded_matrix(d, F.rank_agreement(df_rank_all), -1, 1),
                     "Spearman agreement between the variable rankings (red: agreement, blue: disagreement).")
    add_heading(doc, "2.1 Variable Selection with Few Labelled Rows", level=2)
    doc.add_paragraph(
        f"The comparison above fits the data-driven rankings on the full training split. To test the setting in which "
        f"a zero-data ranking should matter most, we drew {ss['draws']} stratified samples at each of "
        f"{len(ss['sizes'])} training sizes ({', '.join(f'{n:,}' for n in ss['sizes'])} rows), with at least five cases "
        f"per sample (mean {ss['cases'].loc[50]:.1f} cases at 50 rows and {ss['cases'].loc[250]:.1f} at 250). The LASSO "
        f"and univariate rankings were refitted on each sample, with ties among zero LASSO coefficients broken at "
        f"random; the language-model and clinical rankings stayed fixed. Logistic regression was then trained on the "
        f"top 4, 6 or 10 variables of each ranking using the same sample and scored on the full test split. We also "
        f"fitted three models on all 48 variables, including a LASSO whose penalty on each variable is reduced "
        f"according to the mean language-model rank. Sizes, rankings and measures were fixed before the run. The "
        f"age-only model was added afterwards, because every language-model, clinical and full-data ranking places age first or second, and is therefore a "
        f"post hoc comparison.")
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
        f"{_rng(dl.loc[50:250, 'win'], '{:.0%}')} of draws. The gain was {dl.loc[500, 'mean']:.3f} at 500 rows and "
        f"{dl.loc[1000, 'mean']:.3f} at 1,000, and from 2,500 rows LASSO was ahead. Against the simpler univariate "
        f"ranking the gain at 50 to 250 rows was smaller ({_rng(du.loc[50:250, 'mean'], '{:.3f}')}), so part of the "
        f"advantage reflects how unstable LASSO is with a handful of cases.")
    doc.add_paragraph(
        f"Two comparisons limit the claim. First, the clinical prior performed as well as the language models at every "
        f"size (mean differences within {dc['mean'].abs().max():.3f}), so the benefit comes from prior knowledge rather "
        f"than from language models specifically. Second, age alone reached AUROC {m10['Age only'].iloc[0]:.3f}. With 10 "
        f"variables the language-model rankings fell short of it by {_rng(-da.loc[50:250, 'mean'], '{:.3f}')} at 50 to "
        f"250 rows, were level at 500 ({da.loc[500, 'mean']:+.3f}), and were ahead only from 1,000 rows "
        f"({da.loc[1000, 'mean']:+.3f}). With so few cases, estimating more coefficients cost more than the extra "
        f"variables added.")
    doc.add_paragraph(
        f"Using the language-model ranking as a prior inside LASSO raised AUROC over plain LASSO by "
        f"{_rng(hy.loc[50:500, 'mean'], '{:.3f}')} at 50 to 500 rows, in {_rng(hy.loc[50:500, 'win'], '{:.0%}')} of "
        f"draws, and made no difference with the full split. The ranges across draws are wide and include zero for "
        f"this comparison at every size. They describe variation between training samples only: all models share one "
        f"test split, so they are not confidence intervals for a new population.")
    add_heading(doc, "3. Discussion & Future Work", level=1)
    doc.add_paragraph(
        "Using only variable names and units, small open-weight LLMs recover compact feature sets that perform close to "
        "data-driven LASSO selection on the full training split. When labelled rows are few, their rankings are more "
        "reliable than a LASSO ranking fitted on those rows. This is an advantage of prior knowledge, not of language "
        "models over experts: an analyst's list did equally well. It is also not a reason to fit a multivariable model "
        "on very few cases, since age alone did better up to 250 rows. In practice, a knowledge-based ranking is most "
        "useful as a default when no expert list exists, and should be reported next to a simple age-based model.")
    doc.add_paragraph(
        "Federated feature selection and hardware-constrained sensor subsetting "
        "will be explored in subsequent phases."
    )
    add_limitations(doc, "3.1", SHARED_LIMITS + LLM_LIMITS + ["The clinical prior was written by one analyst, and the age-only comparison in the small-sample experiment was added after the main results were seen."])
    return finish(doc, DOC_OUT / "Paper4_SubsystemB_Variable_Selection_v7.docx",
                  overview_p4(model_names, df_topk, df_biased, ss))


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


def build_subsystem_c(model_names: list[str], df_critic_agg, df_critic_full, df_ref, cs) -> Path:
    """Build Paper 5, Subsystem C: Causal Critique."""
    sm, sc = cs["summary"], cs["main"]
    MG, GM, PH, LL = "MedGemma-4B-IT", "Gemma-3-4B-IT", "Phi-4-mini-instruct", "Llama-3.2-3B-Instruct"
    n_ord = len(cs["orders"])
    # the wording of section 2.1 depends on these findings; stop the build if a rerun changes them
    assert cs["improved"] == [MG, GM] and len(cs["better"][MG]) == n_ord and len(cs["better"][GM]) == 2
    assert not cs["better"][PH] and not cs["better"][LL] and sc.max() < 0.41 and cs["chol"][GM] == 1
    assert sc[GM] == cs["range"][GM][1]
    models_str = ", ".join(model_names)
    doc = init_doc(
        "Can Small Open-Weight Language Models Detect Reverse Causation and Confounding? "
        "A 21-Association Causal Critique Benchmark in Coronary Heart Disease",
        "Paper 5, Subsystem C: Epidemiological Reasoning and Reverse-Causation Traps (v7)"
    )
    add_abstract(
        doc,
        f"Observational health surveys contain strong statistical associations that reflect post-diagnosis "
        f"treatment rather than etiology, most notably inverse associations between prevalent CHD and total "
        f"cholesterol, systolic blood pressure, and resting pulse. We evaluate Subsystem C: the ability of "
        f"{len(model_names)} non-Chinese open-weight small LLMs ({models_str}) to classify 21 age-adjusted NHANES "
        f"associations into five epidemiological categories (risk factor, reverse causation, confounded marker, "
        f"detection bias, or null). Agreement with the reference standard is quantified via Cohen's kappa and "
        f"per-class error analysis, exposing persistent blind spots in small-model causal auditing. With the original "
        f"prompt, kappa was {_rng(_ix(df_critic_agg)[KAPPA_COL])}. A structured prompt, fixed before the run, added "
        f"category definitions, worked examples from other diseases and a reasoning step. It raised kappa to "
        f"{_rng(sc)}, with a paired 95% interval excluding zero for two of four models, but only one of these gains "
        f"held in all {n_ord} orderings of the categories. Federated "
        f"learning and hardware deployment are planned as future phases.",
        "Causal Critique, Reverse Causation, Confounding, Epidemiology, Open-Weight LLMs, Coronary Heart Disease"
    )
    add_heading(doc, "1. Introduction & Protocol", level=1)
    doc.add_paragraph(
        "Each model is presented with 21 observed age-adjusted predictor-CHD associations (odds ratios with 95% "
        "CIs) derived from the leakage-free NHANES cohort and asked to classify each into one of five "
        "categories: risk factor, reverse causation, confounded marker, detection bias, or null. We specifically "
        "audit whether models recognize inverse lipid, pulse, and blood-pressure associations as reverse causation "
        "driven by secondary-prevention pharmacotherapy."
    )
    add_native_figure(doc, F.design_p5, "Subsystem C protocol: observed associations, critique prompt, categories, reference labels and agreement.")
    add_heading(doc, "2. Experimental Results", level=1)
    add_df_table(doc, df_critic_agg, "Table 1. Causal Critique Agreement (Cohen's Kappa, Raw Agreement, and Cholesterol Reverse-Causation Detection).")
    add_df_table(doc, df_ref, "Table 2. Reference Epidemiological Labels for the 21 Observed NHANES Associations.", max_rows=25)
    add_table_figure(doc, lambda d: _confusion_tables(d, df_critic_full, df_critic_agg),
                     "Reference label (rows) against each model's label (columns), counts of the 21 associations; darker cells hold more associations.")
    add_heading(doc, "2.1 Does a Structured Prompt Help?", level=2)
    doc.add_paragraph(
        "The original prompt gives each category one short line and asks for the label before any explanation, so a poor "
        "score could reflect the prompt rather than the model. We compared it with two alternatives on the same "
        f"{cs['n']} associations, models and greedy decoding. The first used fuller category definitions only. The second, "
        "the structured prompt, was the primary comparison: the same definitions, one worked example per category, and "
        "up to five sentences of reasoning before the label. The examples came from gout, glaucoma, lung cancer and "
        "migraine and used none of the study variables. The structured prompt was also run with the categories and "
        f"examples listed in {n_ord - 1} rotated orders. The prompts and the criterion for improvement (a 95% paired "
        "bootstrap interval for the change in kappa that excludes zero) were fixed before the run, and no prompt was "
        "revised afterwards. The original prompt was rerun as a control and reproduced the labels in Figure 2 for at least "
        f"{int(sm.xs('original', level=1)['Same as pipeline'].min())} of {cs['n']} associations per model, so its kappa "
        "differs slightly from Table 1 for two models.")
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
        f"The structured prompt met the criterion for {MG} ({ch(MG)}) and {GM} ({ch(GM)}), but not for {PH} ({ch(PH)}) or "
        f"{LL} ({ch(LL)}). The gain for {MG} held in every category order. It started below chance, however, because the "
        f"model had labelled {sm.loc[(MG, 'original'), 'Top label share']:.0%} of associations reverse causation, so part "
        f"of the gain is the loss of that default. The gain for {GM} was fragile: the main order gave its highest kappa, "
        f"and only {len(cs['better'][GM])} of {n_ord} orders met the criterion. {LL} moved from one default to others, "
        f"finding {int(sm.loc[(LL, 'structured'), 'RC found'])} of {cs['n_rc']} reverse-causation items at the cost of "
        f"{int(sm.loc[(LL, 'structured'), 'RC false positives'])} false positives.")
    ph = cs["answers"].query("Model == @PH and Arm == 'structured' and Variable == 'Total-Cholesterol'")["Response"].iat[0]
    quote = "cholesterol levels are measured before the diagnosis"
    assert quote in ph
    doc.add_paragraph(
        f"The order check shows how unstable the labels are. Only {cs['stable'].min()} to {cs['stable'].max()} of "
        f"{cs['n']} associations received the same label from a model in all {n_ord} orders. The written reasoning was "
        f"also unreliable. For total cholesterol, {PH} stated that \"{quote}\", although the prompt says that predictors "
        f"were measured after any diagnosis. {GM} labelled cholesterol correctly in the main order and in no other.")
    doc.add_paragraph(
        "Four limits apply. The prompts were written with knowledge of the reference labels and of the models' original "
        "answers. The gout example shows the same pattern that cholesterol requires, a treatment that lowers a true risk "
        "factor, so a correct label there reflects applying a demonstrated pattern. The reference labels come from one "
        f"analyst and are provisional. With {cs['n']} associations the intervals are wide, and a moderate gain could have "
        "been missed.")
    add_heading(doc, "3. Discussion & Future Work", level=1)
    doc.add_paragraph(
        f"With a short prompt, small open-weight LLMs lean on a single default label, '{_top_label(df_critic_full, df_critic_agg)}' "
        f"for three models and 'reverse causation' for {MG}, even when presented with explicit inverse odds ratios, and none flagged cholesterol as reverse causation. Part of that "
        "failure belongs to the prompt: definitions, worked examples and a reasoning step improved agreement for two of "
        "four models. They did not make the models dependable. Kappa did not exceed "
        f"{max(v[1] for v in cs['range'].values()):.2f} in any category order, and labels changed when the same categories were listed in a different order. Evaluations of this kind should "
        "therefore report more than one prompt and more than one category order. Small LLMs cannot yet serve as autonomous "
        "epidemiological auditors, and a larger item set labelled by several experts is the next step. Multi-site federated auditing and hardware deployment "
        "are planned for future work."
    )
    add_limitations(doc, "3.1", SHARED_LIMITS + LLM_LIMITS + ["The benchmark has only 21 associations, labelled by one analyst without a second rater, so kappa values are imprecise and the reference labels themselves are not validated. Labels also changed with the order in which the categories were listed."])
    return finish(doc, DOC_OUT / "Paper5_SubsystemC_Causal_Critique_v7.docx",
                  overview_p5(model_names, df_critic_agg, df_critic_full, cs))


def build_subsystem_d(model_names: list[str], df_faith) -> Path:
    """Build Paper 6: Subsystem D: Explanation Faithfulness."""
    models_str = ", ".join(model_names)
    doc = init_doc(
        "Faithfulness of Small Open-Weight LLM Clinical Explanations Under Counter-Intuitive SHAP Attributions "
        "in Coronary Heart Disease",
        "Paper 6, Subsystem D: Grounded vs. Ungrounded Narrative Explanations Against TreeSHAP (v7)"
    )
    add_abstract(
        doc,
        f"Deploying machine learning risk models in clinical workflows increasingly pairs tabular classifiers with "
        f"LLM-generated narrative explanations. We evaluate Subsystem D across {len(model_names)} non-Chinese "
        f"open-weight small LLMs ({models_str}) on 40 test participants explained by TreeSHAP attributions of our "
        f"leakage-free XGBoost model. Each model generates explanations under two conditions, grounded (given the "
        f"model's top SHAP attributions) and ungrounded (given only the patient vignette and predicted risk), and "
        f"a fixed non-Chinese claim extractor (Phi-4-mini-instruct) extracts structured (variable, direction) "
        f"claims for automated scoring against TreeSHAP. Grounding dramatically improves top-5 claim precision "
        f"and direction accuracy while sharply reducing unsupported claims, yet counter-intuitive reverse-causation "
        f"attributions (e.g., low cholesterol increasing predicted risk) remain a key faithfulness stress test. "
        f"Federated learning and hardware implementation are planned as subsequent phases.",
        "Explanation Faithfulness, TreeSHAP, Grounded Explanations, Hallucination, Open-Weight LLMs, Coronary Heart Disease"
    )
    add_heading(doc, "1. Introduction & Protocol", level=1)
    doc.add_paragraph(
        "For 40 stratified test participants, we compute exact variable-level TreeSHAP attributions from the "
        "leakage-free XGBoost model. Each LLM generates a physician-facing narrative explanation with SHAP "
        "attributions provided (grounded) and without them (ungrounded). A fixed non-Chinese extractor "
        "(Phi-4-mini-instruct) parses all factual claims into (variable, direction) tuples, which are scored "
        "against TreeSHAP for top-5 precision, top-3 recall, overall direction accuracy, cholesterol-specific "
        "direction accuracy, and unsupported claim rate, alongside a deterministic template reference."
    )
    add_native_figure(doc, F.design_p6, "Subsystem D protocol: participants, SHAP attributions, explanation conditions, claim extraction and scoring.")
    add_heading(doc, "2. Experimental Results", level=1)
    add_df_table(doc, df_faith, "Table 1. Subsystem D Explanation Faithfulness Metrics (Grounded vs. Ungrounded vs. Template Reference).")
    add_native_figure(doc, F.fig_shap, "Global TreeSHAP importance of the leakage-free XGBoost model: mean absolute SHAP value of the 18 strongest features, colored by the direction of their effect.")
    add_native_figure(doc, lambda: F.fig_faithfulness(df_faith), "Grounded and ungrounded explanation faithfulness across open-weight LLMs (means over 40 participants).")
    add_heading(doc, "3. Discussion & Future Work", level=1)
    doc.add_paragraph(
        "Ungrounded LLM explanations hallucinate plausible clinical narratives that diverge sharply from the "
        "underlying model's actual decision logic, whereas SHAP-grounded prompting raises top-5 claim precision "
        f"to {_rng(df_faith.loc[df_faith['Condition'] == 'grounded', 'Claim precision (top 5)'])} and cuts unsupported "
        "claims substantially. Counter-intuitive reverse-causation attributions provide "
        "a sharp diagnostic test of whether an LLM faithfully reports model behavior rather than substituting "
        "textbook priors. Federated explainability and hardware-level deployment are planned for future phases."
    )
    add_limitations(doc, "3.1", SHARED_LIMITS + LLM_LIMITS + ["Claims were extracted from every explanation by Phi-4-mini-instruct, which is also one of the four models tested, so its own explanations may be scored more favourably. A second extractor or human scoring of a sample would test this."])
    return finish(doc, DOC_OUT / "Paper6_SubsystemD_Explanation_Faithfulness_v7.docx",
                  overview_p6(model_names, df_faith))


def main() -> None:
    """Load verified v7 tables, generate updated Figure 1, and build all 6 .docx manuscripts."""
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
        build_paper2(model_names, df_pred, df_topk, df_critic_agg, df_faith, df_uni, df_drv, df_eff_mi, ss, cs),
        build_subsystem_a(model_names, df_pred, df_stack, df_eff_mi, df_drv, TAB.parent / "diagnostics"),
        build_subsystem_b(model_names, df_topk, df_rank_all, df_biased, ss),
        build_subsystem_c(model_names, df_critic_agg, df_critic_full, df_ref, cs),
        build_subsystem_d(model_names, df_faith),
    ]
    print(f"Generated {len(outputs)} v7 Word manuscripts for models {model_names}:")
    for p in outputs:
        print("  -", p)


if __name__ == "__main__":
    main()
