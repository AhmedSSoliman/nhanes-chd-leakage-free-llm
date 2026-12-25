"""Build both CHD manuscripts in the journal template (Manuscript_Template_v2.docx), without authors or affiliations.

The text, tables, figures and citations come from build_all_manuscripts_v7.py, so both versions of a paper share one
source. This script opens the template, builds the paper into it, moves the sections into the template order, and adds the
parts that only the template asks for (structured abstract, discussion and conclusion of Paper 1, declarations).
Bracketed, highlighted text marks what the authors still have to complete.

Run:    python build_submission_v7.py
Output: Manuscripts/submission/ (set CHD_SUBMISSION_OUT for test builds)
"""
import datetime
import os
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.table import Table
from docx.text.paragraph import Paragraph
from matplotlib import font_manager
from PIL import ImageFont

import build_all_manuscripts_v7 as B
from figure_images import save_images

TEMPLATE = Path(os.getenv("CHD_TEMPLATE", str(B.BASE.parent / "Manuscript_Template_v2.docx")))
OUT = Path(os.getenv("CHD_SUBMISSION_OUT", str(B.BASE / "Manuscripts" / "submission")))
TEXT_WIDTH = 6.5                      # inches between the template margins
MAX_ABSTRACT_WORDS = 249              # the template asks for fewer than 250
KEEP_ROWS = 14                        # tables up to this many rows stay on one page
BLACK = RGBColor(0, 0, 0)

ABBREVIATIONS = {
    "AUPRC": "area under the precision-recall curve", "AUROC": "area under the receiver operating characteristic curve",
    "BMI": "body mass index", "CHD": "coronary heart disease", "CI": "confidence interval",
    "GGT": "gamma-glutamyl transferase", "HDL": "high-density lipoprotein", "IQR": "interquartile range",
    "LASSO": "least absolute shrinkage and selection operator", "LLM": "large language model",
    "LLMs": "large language models", "NHANES": "National Health and Nutrition Examination Survey", "OR": "odds ratio",
    "ROC": "receiver operating characteristic", "SD": "standard deviation", "SHAP": "Shapley additive explanations",
}

# ------------------------------------------------------------------------------------------------ paper-specific text
P1 = {
    "file": "Paper1_CHD_LeakageFree_submission.docx",
    "title": "Resampling before the train-test split inflates coronary heart disease detection in NHANES: a leakage audit, "
             "calibration, and reverse-causation study",
    "keywords": "coronary heart disease, NHANES, data leakage, NearMiss-2, calibration, reverse causation, temporal validation",
    "abstract": [
        ("Background", "Some machine learning studies of heart disease report accuracy near 99%. Balancing the classes before "
         "the train-test split can produce such figures without a better model. We measured this effect for coronary heart "
         "disease (CHD) in a national survey and set a leakage-free benchmark."),
        ("Methods", "We analyzed 37,079 adults (1,508 with self-reported CHD) from nine cycles of the National Health and "
         "Nutrition Examination Survey (1999 to 2016) with 48 predictors. NearMiss-2 undersampling before the split was "
         "compared with the same method confined to the training data. Models were compared by five-fold cross-validation and "
         "examined for calibration, net benefit, age-adjusted associations, temporal stability, a broader outcome and "
         "survey weights."),
        ("Results", "With pre-split resampling, a random forest reached an area under the receiver operating "
         "characteristic curve (AUROC) of 0.988, against 0.690 with resampling confined to the training data. "
         "Without leakage, XGBoost (AUROC 0.875, 95% CI 0.867 to 0.882) and logistic regression (0.870, 95% CI 0.861 to 0.878) "
         "discriminated almost equally well, and logistic regression was better calibrated (slope 0.975 against 0.933). "
         "Lower total cholesterol, pulse and systolic blood pressure were associated with CHD, consistent "
         "with treatment after diagnosis. The findings held with heart attack and angina added to the outcome (2,660 "
         "cases). With survey weights, discrimination was similar, but XGBoost had the slope closer to 1."),
        ("Conclusions", "Resampling before the split made a weak protocol look nearly perfect. Without leakage, simple logistic "
         "regression was close to the best model. These models detect existing disease and do not estimate causal risk."),
    ],
    "aims": "This study aims to evaluate how much resampling before the split inflates the apparent performance of CHD models "
            "in NHANES, and how well models built without leakage discriminate, stay calibrated and hold up over later survey "
            "cycles.",
    # (template heading, level, heading in the main builder whose content follows; None: text given under "extra")
    "plan": [
        ("INTRODUCTION", 1, "1. Introduction"), ("Related work", 2, "1.1 Related work"), (None, 0, "aims"),
        ("METHODS", 1, None),
        ("Cohort and leakage-free experimental protocol", 2, "2. Cohort and Leakage-Free Experimental Protocol"),
        ("RESULTS", 1, None),
        ("Resampling leakage audit and classical benchmark results", 2,
         "3. Resampling Leakage Audit and Classical Benchmark Results"),
        ("Subgroup fairness, reverse causation, and temporal validation", 2,
         "4. Subgroup Fairness, Reverse Causation, and Temporal Validation"),
        ("Sensitivity to the outcome definition", 2, "4.1 Sensitivity to the outcome definition"),
        ("Sensitivity to the survey weights", 2, "4.2 Sensitivity to the survey weights"),
        ("DISCUSSION", 1, "discussion"),
        ("Planned next-phase extensions (future work)", 2, "5. Planned Next-Phase Extensions (Future Work)"),
        ("Limitations", 2, "5.1 Limitations"),
        ("CONCLUSION", 1, "conclusion"),
    ],
    "discussion": lambda c: [
        "The high accuracy obtained after resampling before the split is an artifact of the protocol. When NearMiss-2 was "
        "confined to the training data and the test data kept their natural prevalence, the same random forest found 94.7% of "
        "the cases, but only 4.4% of the participants it flagged had CHD. A similar pattern has been reported for a published "
        f"heart disease study, whose accuracy of 99% {c('iacobescu')} fell to about 80% once the balancing was corrected "
        f"{c('eltawil')}. The authors of that study have replied {c('reply')}. Resampling the training data alone did not help "
        "either, because the AUROC was higher without any resampling (0.845). Earlier work also found that imbalance "
        f"corrections harm calibration without improving discrimination {c('goorbergh')}.",
        "Without leakage, a regularized logistic regression came within 0.005 AUROC of the best model, and its calibration was "
        "closer to ideal. A simple and portable model is therefore a reasonable choice for this task. Age alone reached an "
        "AUROC of 0.817, so much of the discrimination seen in the whole cohort reflects age. This also helps to explain why "
        "the AUROC was lower within age bands and in participants with diabetes, where age varies less. With the survey "
        "weights applied, both models discriminated slightly better, but XGBoost then had the calibration slope closer to 1 "
        "and logistic regression the calibration-in-the-large closer to 0. Neither model was better calibrated on both "
        "measures in the weighted population.",
        "Total cholesterol, systolic blood pressure and resting pulse were inversely associated with CHD, which is opposite to "
        "the known causal direction. Treatment after diagnosis is a likely explanation, since statins, antihypertensives and "
        "beta-blockers lower these measurements. The associations became weaker but kept their direction when self-reported "
        "heart attack and angina were added to the outcome. Models trained on such data detect existing disease, and their "
        "coefficients should not be read as estimates of causal risk.",
    ],
    "conclusion": lambda c: [
        "Resampling before the train-test split raised the AUROC of a random forest from 0.690 to 0.988 in NHANES, and that gain "
        "was lost when the test data kept their natural prevalence. Without leakage, XGBoost and logistic regression detected "
        "prevalent CHD almost equally well. Logistic regression was better calibrated in the unweighted analysis, although not "
        "on every measure with the survey weights. Discrimination was stable over later "
        "survey cycles, and the main findings held under a broader definition of the outcome. Inverse associations for cholesterol and related "
        "measures likely reflect treatment after diagnosis, so these models describe existing disease and not causal risk."],
}

P2 = {
    "file": "Paper2_LLM_Evaluation_submission.docx",
    "title": "Do small open-weight language models know when not to trust the data? A baseline-anchored evaluation of "
             "prediction, variable selection, causal critique, and explanation faithfulness in CHD",
    "keywords": "open-weight language models, coronary heart disease, tabular prediction, variable selection, causal critique, "
                "explanation faithfulness, NHANES",
    "abstract": [
        ("Background", "Small open-weight language models are proposed as tabular clinical predictors, variable selectors, causal "
         "reviewers and explainers. These uses are usually studied separately, on different data."),
        ("Methods", "We evaluated four models (Phi-4-mini-instruct, Llama-3.2-3B-Instruct, MedGemma-4B-IT, Gemma-3-4B-IT) on "
         "national survey data on coronary heart disease (37,079 adults, 48 predictors). Four experiments, each with a classical "
         "reference, covered prediction with 0 to 32 in-context examples, ranking of variables from names and units alone, "
         "labelling of 21 associations by causal category, and faithfulness of written explanations to TreeSHAP attributions."),
        ("Results", "The best prediction (area under the receiver operating characteristic curve, AUROC, 0.727) matched logistic "
         "regression trained on 100 rows and fell short of age alone (0.787). In-context examples never improved on the best "
         "zero-shot result, and for Llama-3.2-3B-Instruct they removed the zero-shot signal. Rankings from names alone came "
         "close to LASSO (top-10 AUROC 0.845 to 0.862 against 0.866) and beat a LASSO ranking fitted on 50 to 250 rows, "
         "although at those sizes an analyst's prior did as well and age alone did better. Agreement on causal labels was poor "
         "(kappa -0.13 to 0.28, and 0.10 to 0.39 with a structured prompt). Top-5 claim precision of explanations was 0.72 to "
         "0.81 with SHAP values supplied and 0.25 to 0.38 without."),
        ("Conclusions", "Small open-weight models did not replace simple baselines in any of the four tasks. They were most "
         "useful when the task rested on prior knowledge or on information supplied in the prompt."),
    ],
    "aims": None,                                             # the last paragraph of Related work states the aim
    "replace": [("This study compares all four uses in", "This study aims to evaluate all four uses in"),
                ("The leakage-free benchmark itself is reported in Paper 1 [1].",
                 "The leakage-free benchmark itself is reported in a companion study [1]."),
                ("are those of Paper 1 [1].", "are those of the companion study [1]."),
                ("Soliman A, et al. Resampling", "Resampling")],
    "plan": [
        ("INTRODUCTION", 1, "1. Introduction"), ("Related work", 2, "1.1 Related work"),
        ("METHODS", 1, "2. Methods"),
        ("Data, split and models", 2, "2.1 Data, split and models"),
        ("Experiment A: prediction", 2, "2.2 Experiment A: prediction"),
        ("Experiment B: variable selection", 2, "2.3 Experiment B: variable selection"),
        ("Experiment C: causal critique", 2, "2.4 Experiment C: causal critique"),
        ("Experiment D: explanation faithfulness", 2, "2.5 Experiment D: explanation faithfulness"),
        ("Statistical comparison", 2, "2.6 Statistical comparison"),
        ("RESULTS", 1, "3. Results"),
        ("All models on the same participants", 2, "3.1 All models on the same participants"),
        ("Experiment A: prediction", 2, "3.2 Experiment A: prediction"),
        ("Few-shot loss of the P(Yes) signal in Llama-3.2-3B-Instruct", 3,
         "3.2.1 Few-shot loss of the P(Yes) signal in Llama-3.2-3B-Instruct"),
        ("Experiment B: variable selection", 2, "3.3 Experiment B: variable selection"),
        ("Variable selection with few labelled rows", 3, "3.3.1 Variable selection with few labelled rows"),
        ("Experiment C: causal critique", 2, "3.4 Experiment C: causal critique"),
        ("Does a structured prompt help?", 3, "3.4.1 Does a structured prompt help?"),
        ("Experiment D: explanation faithfulness", 2, "3.5 Experiment D: explanation faithfulness"),
        ("Does the claim extractor matter?", 3, "3.5.1 Does the claim extractor matter?"),
        ("DISCUSSION", 1, "4. Discussion"),
        ("Future directions", 2, "future"),
        ("Limitations", 2, "4.1 Limitations"),
        ("CONCLUSION", 1, "conclusion"),
    ],
    "future": lambda c: [
        "The limits listed below set the next steps. A blinded second rating of the 21 causal reference labels and human scoring "
        "of a sample of the extracted claims would test the references used here. The four experiments should also be repeated "
        "in another population, with larger models and with other prompt wording and decoding settings."],
    "conclusion": lambda c: [
        "Small open-weight models were weak tabular predictors that ranked participants less well than age alone. They were "
        "useful where the task rested on prior knowledge or on information handed to them, as when they ranked variables without "
        "data or explained a model whose attributions they were given. An analyst's list supplied the same prior knowledge "
        "equally well, however, and with very few labelled rows age alone did better. The models were not reliable judges of "
        "causal structure. Because few-shot prompting can erase what predictive signal they have, each configuration must be "
        "checked before use."],
}

# [[...]] marks a highlighted placeholder that the authors must complete.
DECLARATIONS = [
    ("Acknowledgements", "[[To be completed by the authors.]]"),
    ("Author Contributions", "[[To be completed by the authors.]]"),
    ("AI use", "[[To be completed by the authors according to the policy of the journal.]]"),
    ("Supplementary Material", "Not applicable."),
    ("Funding", "This research was supported by [[grant or award]] from the [[funder]]. The funder had no role in the design, "
     "data collection, data analysis, and reporting of this study. [[Authors to confirm or replace.]]"),
    ("Conflicts of Interest", "All authors declare no financial or non-financial competing interests. [[Authors to confirm.]]"),
    ("Ethical Approval and Informed Consent to Participate", "This study is a secondary analysis of public, de-identified data. "
     "The National Center for Health Statistics Ethics Review Board approved the NHANES protocols, and participants gave "
     "informed consent. [[Authors to confirm that no further institutional review was required.]]"),
    ("Data Availability", "The NHANES files are publicly available from the National Center for Health Statistics "
     "(https://www.cdc.gov/nchs/nhanes/). The analysis code is available at [[repository link]]."),
]


# ------------------------------------------------------------------------------------------- building in the template
class TemplateCitations(B.Citations):
    """Numbers citations as the main builder does and keeps the object, so the list can be written in template style."""
    last = None

    def __init__(self, refs: dict):
        """Remember the most recent citation list."""
        super().__init__(refs)
        TemplateCitations.last = self

    def write(self, doc) -> None:
        """Only check that every reference is cited; assemble() writes the list."""
        assert set(self.order) == set(self.refs), f"uncited: {set(self.refs) - set(self.order)}"


def template_doc(title: str, subtitle: str, authors: str = "") -> Document:
    """Empty copy of the template (styles, margins, headers) in place of the main builder's title block."""
    doc = Document(str(TEMPLATE))
    for el in list(doc.element.body):
        if not el.tag.endswith("}sectPr"):
            doc.element.body.remove(el)
    for level, italic in ((1, False), (2, True), (3, True)):
        st = doc.styles[f"Heading {level}"]
        st.font.color.rgb, st.font.size, st.font.name = BLACK, Pt(12), "Times New Roman"
        st.font.bold, st.font.italic = level == 1, italic
        fonts = st.element.rPr.rFonts
        for a in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{a}"), None)
        st.paragraph_format.keep_with_next = True
        if level == 3:
            st.font.underline = False
            st.paragraph_format.left_indent = Inches(0.25)       # tells level 3 from level 2, both are italic
    cp, now = doc.core_properties, datetime.datetime.now()
    cp.author = cp.last_modified_by = cp.keywords = cp.comments = ""
    cp.title, cp.created, cp.modified, cp.revision = title, now, now, 1
    doc._chd = B.DocState()
    doc._blocks = {}                                             # "Table 1" -> its XML elements
    doc._template = True                                         # supplementary tables go to a separate file
    return doc


def recorded(add):
    """Wrap a display function of the main builder so that the elements of each table or figure are remembered."""
    def wrapper(doc, *args, **kwargs):
        """Add the display item and store its elements under its label."""
        n = len(doc.element.body)
        add(doc, *args, **kwargs)
        caption = doc._chd.items[-1][3]
        doc._blocks[caption.split(".")[0]] = [e for e in list(doc.element.body)[n - 1:] if not e.tag.endswith("}sectPr")]
    return wrapper


def words_in(item) -> str:
    """Text of a display item (caption, table cells, chart labels), used to find the abbreviations it needs."""
    _, kind, payload, caption = item
    if kind == "table":
        df = payload[0]
        return " ".join([caption, *map(str, df.columns), *df.astype(str).to_numpy().ravel()])
    if kind == "native":
        xml = [p[1] if p[0] == "chart" else p[1].drawing(1, "x") for p in payload()]
        return caption + " " + re.sub(r"<[^>]+>", " ", " ".join(xml))
    return caption


def abbreviation_note(text: str) -> str:
    """'AUROC, area under ...; CI, ...' for the abbreviations found in the text."""
    found = {k for k in ABBREVIATIONS if re.search(rf"(?<![\w-]){k}(?![\w-])", text)}
    if "LLMs" in found:
        found.discard("LLM")
    return "; ".join(f"{k}, {ABBREVIATIONS[k]}" for k in sorted(found, key=str.lower))


def single(p, after: float = 0, before: float = 0) -> None:
    """Single line spacing for captions, pictures and table notes."""
    f = p.paragraph_format
    f.line_spacing_rule, f.space_after, f.space_before = WD_LINE_SPACING.SINGLE, Pt(after), Pt(before)


def style_display(doc, item) -> None:
    """Bold label, black text, abbreviations and single spacing for one table or figure."""
    _, kind, _, caption = item
    label = caption.split(".")[0]
    els = doc._blocks[label]
    note = abbreviation_note(words_in(item))
    for el in els:
        if el.tag.endswith("}tbl"):
            header = el.findall(qn("w:tr"))[0] if kind == "table" else None
            fit_columns(Table(el, doc))
            keep = len(el.findall(qn("w:tr"))) <= KEEP_ROWS
            for pr in el.iter(qn("w:p")):
                p = Paragraph(pr, doc)
                f = p.paragraph_format
                f.line_spacing_rule = WD_LINE_SPACING.SINGLE
                if kind == "table":
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                f.keep_with_next = keep or None
            if header is not None:
                for shd in header.iter(qn("w:shd")):
                    shd.set(qn("w:fill"), "D9D9D9")
                for c in header.iter(qn("w:color")):
                    c.set(qn("w:val"), "000000")
                pr = header.get_or_add_trPr()
                if pr.find(qn("w:tblHeader")) is None:
                    pr.append(OxmlElement("w:tblHeader"))
            for tr in el.findall(qn("w:tr")):
                if tr.get_or_add_trPr().find(qn("w:cantSplit")) is None:
                    tr.trPr.insert(0, OxmlElement("w:cantSplit"))
            continue
        p = Paragraph(el, doc)
        single(p, after=3, before=3)
        p.paragraph_format.keep_with_next = True
        if p.text != caption:
            continue
        for r in p.runs:
            r._r.getparent().remove(r._r)
        body = caption[len(label) + 1:].strip()
        if kind != "table" and note:
            body += f" Abbreviations: {note}."
        for text, bold in ((f"{label}. ", True), (body, False)):
            r = p.add_run(text)
            r.bold, r.italic, r.font.size = bold, False, Pt(11)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if kind == "table" else WD_ALIGN_PARAGRAPH.CENTER
        single(p, after=4 if kind == "table" else 14, before=10 if kind == "table" else 0)
        p.paragraph_format.keep_with_next, p.paragraph_format.keep_together = kind == "table", True
    if kind == "table":
        p = doc.add_paragraph()
        r = p.add_run(f"Abbreviations: {note}." if note else "")
        r.font.size = Pt(10)
        single(p, after=14, before=3)
        els.append(p._p)


def fit_columns(tbl) -> None:
    """Share the text width between the columns so that no word is broken; the rest is divided by text length."""
    rows = [[c.text for c in r.cells] for r in tbl.rows]
    size = max((r.font.size.pt for c in tbl.rows[-1].cells for p in c.paragraphs for r in p.runs if r.font.size), default=8.5)
    draw = ImageFont.truetype(font_manager.findfont("DejaVu Serif:bold"), 100)       # scaled to Times bold

    def inches(t):
        """Printed width of a text in inches."""
        return draw.getlength(t) / 100 * size / 72 * 0.9

    cols = list(zip(*rows))
    least = [max(inches(w) for t in col for w in (re.split(r"[\s]+|(?<=-)", t) or [""]) if w is not None) + 0.17 for col in cols]
    if sum(least) > TEXT_WIDTH:                                    # shrink the text of a table that is too wide
        assert size > 6, f"table too wide: {sum(least):.2f} in, {rows[0]}"
        for c in (c for r in tbl.rows for c in r.cells):
            for run in (run for p in c.paragraphs for run in p.runs):
                run.font.size = Pt(size - 0.5)
        return fit_columns(tbl)
    want = [max(max(inches(t) for t in col) + 0.17 - m, 0) for col, m in zip(cols, least)]
    spare = TEXT_WIDTH - sum(least)
    widths = [m + (spare * w / sum(want) if sum(want) else spare / len(cols)) for m, w in zip(least, want)]
    tbl.autofit = False
    for j, w in enumerate(widths):
        tbl.columns[j].width = Inches(w)
        for c in tbl.columns[j].cells:
            c.width = Inches(w)


def cited_labels(text: str) -> set:
    """Labels such as 'Table 3' cited in a paragraph, including 'Tables 10 and 11'."""
    return {f"{k} {n}" for k, a in re.findall(r"(Table|Figure)s? ((?:\d+(?:, | and )?)+)", text)
            for n in re.findall(r"\d+", a)}


def assemble(doc, spec: dict, cite) -> None:
    """Move the built content into the order of the template and add the parts only the template asks for."""
    body, st = doc.element.body, doc._chd
    in_block = {id(e) for els in doc._blocks.values() for e in els}
    sections, key = {}, None
    for el in list(body):
        if el.tag.endswith("}sectPr"):
            continue
        body.remove(el)
        if id(el) in in_block:
            continue
        p = Paragraph(el, doc)
        if p.style.name.startswith("Heading"):
            key = p.text
            assert key not in sections, f"repeated heading {key}"
            sections[key] = []
        else:
            assert key, f"text before the first heading: {p.text}"
            sections[key].append(el)
    for item in st.items:
        style_display(doc, item)

    def text(t: str, style: str = "Normal", bold_lead: str = None):
        """Body paragraph; [[...]] becomes highlighted text in single brackets."""
        p = doc.add_paragraph(style=style)
        if bold_lead:
            p.add_run(bold_lead).bold = True
        for part in re.split(r"(\[\[.*?\]\])", t):
            if part:
                r = p.add_run(part[1:-1] if part.startswith("[[") else part)
                if part.startswith("[["):
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        return p

    def page_break():
        """Start the next part on a new page."""
        doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)

    p = doc.add_paragraph()
    r = p.add_run(spec["title"])
    r.bold, r.font.size = True, Pt(14)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    text(spec["keywords"], bold_lead="Keywords: ")
    page_break()
    doc.add_heading("ABSTRACT", 1)
    n_words = sum(len(f"{a}: {t}".split()) for a, t in spec["abstract"])
    assert n_words <= MAX_ABSTRACT_WORDS, f"abstract has {n_words} words"
    assert not re.search(r"\[\d", " ".join(t for _, t in spec["abstract"])), "citation in the abstract"
    for lead, t in spec["abstract"]:
        text(t, bold_lead=f"{lead}: ")
    page_break()

    supplement = getattr(st, "supplement", [])
    todo, used = {k: v for k, v in doc._blocks.items() if k not in supplement}, {"Abstract"}
    for heading, level, source in spec["plan"]:
        if heading:
            doc.add_heading(heading, level)
        if source in ("aims", "discussion", "future", "conclusion"):
            for t in [spec["aims"]] if source == "aims" else spec[source](cite):
                text(t)
            continue
        if source is None:
            continue
        used.add(source)
        for el in sections[source]:
            body.insert(len(body) - 1, el)
            p = Paragraph(el, doc)
            for old, new in spec.get("replace", []):
                for r in p.runs:
                    r.text = r.text.replace(old, new) if old in r.text else r.text
            for label in [k for k in todo if k in cited_labels(p.text)]:          # displays follow their first citation
                kind = label.split()[0]
                first = next(k for k in todo if k.startswith(kind))
                assert label == first, f"{label} is cited before {first}"
                for e in todo.pop(label):
                    body.insert(len(body) - 1, e)
    assert not todo, f"displays without a citation: {list(todo)}"
    assert set(sections) == used, f"sections left out: {set(sections) - used}"
    page_break()
    for lead, t in DECLARATIONS:
        if lead == "Supplementary Material" and supplement:
            t = f"Tables {supplement[0][6:]} to {supplement[-1][6:]} are provided in a separate supplementary file."
        text(t, bold_lead=f"{lead}: ")
    page_break()
    doc.add_heading("REFERENCES", 1)
    for n, k in enumerate(cite.order, 1):
        ref = cite.refs[k]
        for old, new in spec.get("replace", []):
            ref = ref.replace(old, new)
        text(f"{n}.\t{ref}", style="Bibliography")


def check(doc, spec: dict) -> None:
    """No author names, no leftover references to the other version, and every number of the new text occurs in the body."""
    paras = [p.text for p in doc.paragraphs]
    full = "\n".join(paras)
    front = full.split("REFERENCES")[0]
    assert not re.search(r"Soliman|Bihorac|University of Florida|Gainesville|github", full, re.I), "author or affiliation"
    assert "Paper 1" not in full and "Paper 2" not in full and "—" not in full
    for old, new in spec.get("replace", []):
        assert old not in full and new in full, old
    abstract = " ".join(t for _, t in spec["abstract"])
    cells = " ".join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    main = front.split("INTRODUCTION", 1)[1]
    added = [t for k in ("discussion", "future", "conclusion") if k in spec for t in spec[k](TemplateCitations.last)]
    new = " ".join([abstract, *added])
    for t in added:
        assert t in main
        main = main.replace(t, "")
    known = set(re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+|\d{2,}", main + " " + cells))
    missing = {n for n in re.findall(r"\d{1,3}(?:,\d{3})+|\d+\.\d+|\d{2,}", re.sub(r"\[[\d,]+\]", "", new)) if n not in known}
    derived = {"94.7", "4.4", "0.005"}          # recall and precision of Table 1 as percentages; AUROC difference in Table 2
    assert missing <= derived, f"numbers that are not in the results: {missing - derived}"


def save_supplement(doc, spec: dict) -> Path:
    """Write the supplementary tables (already styled) to <paper>_supplementary.docx in the template's layout."""
    import copy
    sup = Document(str(TEMPLATE))
    body = sup.element.body
    for el in list(body):
        if not el.tag.endswith("}sectPr"):
            body.remove(el)
    p = sup.add_paragraph()
    r = p.add_run("Supplementary material")
    r.bold, r.font.size = True, Pt(14)
    sup.add_paragraph(spec["title"])
    for label in doc._chd.supplement:
        for el in doc._blocks[label]:
            assert not el.xpath(".//pic:pic"), "pictures are not copied to the supplementary file"
            body.insert(len(body) - 1, copy.deepcopy(el))
    cp = sup.core_properties
    cp.author = cp.last_modified_by = cp.keywords = cp.comments = ""
    cp.title, cp.revision = "Supplementary material", 1
    out = OUT / spec["file"].replace(".docx", "_supplementary.docx")
    sup.save(str(out))
    return out


def build(spec: dict):
    """A replacement for the main builder's finish(): assemble in template order, check and save with image figures."""
    def finish(doc, out, overview):
        """Assemble, check and save one paper."""
        assemble(doc, spec, TemplateCitations.last)
        check(doc, spec)
        OUT.mkdir(parents=True, exist_ok=True)
        save_images(doc, doc._chd.charts, OUT / spec["file"], text_width=TEXT_WIDTH - 0.2)
        if getattr(doc._chd, "supplement", None):
            save_supplement(doc, spec)
        return OUT / spec["file"]
    return finish


def main() -> None:
    """Build both papers in the template."""
    B.init_doc = template_doc
    B.Citations = TemplateCitations
    B.add_abstract = lambda doc, text, keywords: doc.add_heading("Abstract", 1)       # replaced by the structured abstract
    for name in ("add_df_table", "add_native_figure", "add_table_figure"):
        setattr(B, name, recorded(getattr(B, name)))
    specs = iter([P1, P2])
    B.finish = lambda doc, out, overview: build(next(specs))(doc, out, overview)
    for path in B.build_both()[0]:
        print("Saved", path)


if __name__ == "__main__":
    main()
