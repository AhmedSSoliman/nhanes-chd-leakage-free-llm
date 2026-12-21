"""Native, editable Word charts for the CHD manuscripts (chart XML with an embedded workbook).

Builds on wordfig.py in this folder (shape groups, chart embedding, house style) and adds
the two chart forms the CHD figures need:
  xy_chart  : scatter chart with straight lines and/or markers (ROC, PR, calibration, decision and learning curves)
  bar_chart : clustered bars, vertical or horizontal, optional custom error bars, per-bar colours, log value axis
Every chart carries its numbers in an embedded workbook, so Word's "Edit Data" opens and edits them.
"""
import io
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wordfig import Group, Package, chart_inline, _rich, _txpr, INK, SUB, AXIS, GRID  # noqa: E402

PALETTE = ["1F77B4", "D62728", "2CA02C", "FF7F0E", "9467BD", "8C564B", "E377C2", "7F7F7F", "17BECF", "BCBD22"]
NS = ('xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')


def _num(v):
    """Number as chart XML text; blank for missing or infinite values."""
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else repr(float(v))


def _col(i):
    """Spreadsheet column letters for a zero-based index (0 -> A, 26 -> AA)."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _cache(vals):
    """Numeric cache XML so Word can draw the chart without opening the embedded workbook."""
    pts = "".join(f'<c:pt idx="{i}"><c:v>{_num(v)}</c:v></c:pt>' for i, v in enumerate(vals) if _num(v) != "")
    return f'<c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="{len(vals)}"/>{pts}</c:numCache>'


def _strcache(vals):
    """Text (category) cache XML for a chart series."""
    pts = "".join(f'<c:pt idx="{i}"><c:v>{escape(str(v))}</c:v></c:pt>' for i, v in enumerate(vals))
    return f'<c:strCache><c:ptCount val="{len(vals)}"/>{pts}</c:strCache>'


def _ln(colour, w=1.5, dash=None):
    """Line style XML: colour, width in points and optional dash."""
    d = f'<a:prstDash val="{dash}"/>' if dash else ""
    return f'<a:ln w="{int(w * 12700)}" cap="rnd"><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill>{d}<a:round/></a:ln>'


def _axis(ax_id, cross_id, pos, title, lo=None, hi=None, fmt="General", log=False, grid=True, cross_at=None,
          delete=False, kind="val", crosses="autoZero", tick_labels="nextTo", major=None):
    """XML for one chart axis (value or category) with scaling, title, number format and gridlines."""
    scal = (f'<c:scaling>{"<c:logBase val=\"10\"/>" if log else ""}<c:orientation val="minMax"/>'
            f'{f"<c:max val=\"{hi}\"/>" if hi is not None else ""}{f"<c:min val=\"{lo}\"/>" if lo is not None else ""}'
            f'</c:scaling>')
    gl = (f'<c:majorGridlines><c:spPr><a:ln w="6350"><a:solidFill><a:srgbClr val="{GRID}"/></a:solidFill></a:ln>'
          f'</c:spPr></c:majorGridlines>') if grid else ""
    ttl = f'<c:title>{_rich(title, 800)}<c:overlay val="0"/></c:title>' if title else ""
    cr = f'<c:crossesAt val="{cross_at}"/>' if cross_at is not None else f'<c:crosses val="{crosses}"/>'
    common = (f'<c:axId val="{ax_id}"/>{scal}<c:delete val="{1 if delete else 0}"/><c:axPos val="{pos}"/>{gl}{ttl}'
              f'<c:numFmt formatCode="{escape(fmt)}" sourceLinked="0"/><c:majorTickMark val="out"/>'
              f'<c:minorTickMark val="none"/><c:tickLblPos val="{tick_labels}"/><c:spPr><a:ln w="9525"><a:solidFill>'
              f'<a:srgbClr val="{AXIS}"/></a:solidFill></a:ln></c:spPr>{_txpr(750)}<c:crossAx val="{cross_id}"/>{cr}')
    if kind == "cat":
        return (f'<c:catAx>{common}<c:auto val="1"/><c:lblAlgn val="ctr"/><c:lblOffset val="100"/>'
                f'<c:tickLblSkip val="1"/><c:noMultiLvlLbl val="0"/></c:catAx>')
    mu = f'<c:majorUnit val="{major}"/>' if major else ""
    return f'<c:valAx>{common}<c:crossBetween val="midCat"/>{mu}</c:valAx>'


def _wrap(title, plot, legend=True, legend_pos="b"):
    """Wrap a plot area in a complete chart XML document with title and legend."""
    leg = (f'<c:legend><c:legendPos val="{legend_pos}"/><c:overlay val="0"/>{_txpr(700)}</c:legend>'
           if legend else "")
    ttl = (f'<c:title>{_rich(title, 900, True)}<c:overlay val="0"/></c:title><c:autoTitleDeleted val="0"/>'
           if title else '<c:autoTitleDeleted val="1"/>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<c:chartSpace {NS}><c:date1904 val="0"/><c:lang val="en-US"/><c:roundedCorners val="0"/><c:chart>{ttl}'
            f'<c:plotArea><c:layout/>{plot}<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr></c:plotArea>{leg}'
            '<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart>'
            '<c:spPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:ln><a:noFill/></a:ln></c:spPr>'
            f'{_txpr(800)}<c:externalData r:id="rId1"><c:autoUpdate val="0"/></c:externalData></c:chartSpace>')


def _xlsx(fill):
    """Build the embedded workbook that holds a chart's data, filled by fill(ws)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    fill(ws)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def xy_chart(title, series, x_title, y_title, x_range=(None, None), y_range=(None, None), x_log=False,
             x_fmt="General", y_fmt="General", legend=True, x_major=None, y_major=None):
    """series: list of dicts(name, x, y, colour=None, dash=None, width=1.5, marker=None ('circle', 'square',
    'diamond', 'triangle', 'star'), line=True, marker_size=5). Returns (chart xml, xlsx bytes)."""
    n = max(len(s["x"]) for s in series)

    def fill(ws):
        """Write the chart's series into the embedded worksheet, in the layout the chart XML refers to."""
        for k, s in enumerate(series):
            cx, cy = 2 * k + 1, 2 * k + 2
            ws.cell(1, cx, f"{s['name']} (x)")
            ws.cell(1, cy, s["name"])
            for i, (a, b) in enumerate(zip(s["x"], s["y"])):
                ws.cell(i + 2, cx, None if _num(a) == "" else float(a))
                ws.cell(i + 2, cy, None if _num(b) == "" else float(b))

    sers = ""
    for k, s in enumerate(series):
        col = s.get("colour") or PALETTE[k % len(PALETTE)]
        X, Y = _col(2 * k), _col(2 * k + 1)
        m = len(s["x"])
        ln = _ln(col, s.get("width", 1.5), s.get("dash")) if s.get("line", True) else "<a:ln><a:noFill/></a:ln>"
        mk = s.get("marker")
        marker = (f'<c:marker><c:symbol val="{mk}"/><c:size val="{s.get("marker_size", 5)}"/><c:spPr>'
                  f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill><a:ln w="6350"><a:solidFill>'
                  f'<a:srgbClr val="FFFFFF"/></a:solidFill></a:ln></c:spPr></c:marker>'
                  if mk else '<c:marker><c:symbol val="none"/></c:marker>')
        sers += (f'<c:ser><c:idx val="{k}"/><c:order val="{k}"/><c:tx><c:strRef><c:f>Sheet1!${Y}$1</c:f>'
                 f'{_strcache([s["name"]])}</c:strRef></c:tx><c:spPr>{ln}</c:spPr>{marker}'
                 f'<c:xVal><c:numRef><c:f>Sheet1!${X}$2:${X}${m + 1}</c:f>{_cache(s["x"])}</c:numRef></c:xVal>'
                 f'<c:yVal><c:numRef><c:f>Sheet1!${Y}$2:${Y}${m + 1}</c:f>{_cache(s["y"])}</c:numRef></c:yVal>'
                 f'<c:smooth val="0"/></c:ser>')
    plot = (f'<c:scatterChart><c:scatterStyle val="lineMarker"/><c:varyColors val="0"/>{sers}'
            '<c:axId val="9001"/><c:axId val="9002"/></c:scatterChart>'
            + _axis(9001, 9002, "b", x_title, *x_range, fmt=x_fmt, log=x_log, grid=False, major=x_major)
            + _axis(9002, 9001, "l", y_title, *y_range, fmt=y_fmt, major=y_major))
    return _wrap(title, plot, legend), _xlsx(fill)


def bar_chart(title, categories, series, value_title, horizontal=False, value_range=(None, None), log=False,
              cross_at=None, fmt="General", labels=False, label_fmt="0.00", legend=True, gap=60, cat_font=750):
    """series: list of dicts(name, values, colour=None, err_lo=None, err_hi=None (absolute bounds),
    point_colours=None (one colour per category)). Returns (chart xml, xlsx bytes)."""
    n = len(categories)
    tops = [float(v) for s in series if s.get("err_hi") is not None for v in s["err_hi"] if _num(v) != ""]
    if tops and value_range[1] is None and not log:      # an automatic axis ignores error bars and can cut them off
        step = 10 ** math.floor(math.log10(max(tops)))
        step = next(m * step for m in (0.2, 0.5, 1, 2) if max(tops) / (m * step) <= 8)
        value_range = (value_range[0], round(math.ceil(max(tops) * 1.02 / step) * step, 10))

    def fill(ws):
        """Write the chart's series into the embedded worksheet, in the layout the chart XML refers to."""
        ws.cell(1, 1, "")
        c = 2
        for s in series:
            ws.cell(1, c, s["name"])
            for i, v in enumerate(s["values"]):
                ws.cell(i + 2, c, None if _num(v) == "" else float(v))
            c += 1
            for key in ("err_lo", "err_hi"):
                if s.get(key) is not None:
                    ws.cell(1, c, f"{s['name']} ({'lower' if key == 'err_lo' else 'upper'})")
                    for i, v in enumerate(s[key]):
                        ws.cell(i + 2, c, None if _num(v) == "" else float(v))
                    c += 1
        for i, cat in enumerate(categories):
            ws.cell(i + 2, 1, str(cat))

    cat_xml = f'<c:cat><c:strRef><c:f>Sheet1!$A$2:$A${n + 1}</c:f>{_strcache(categories)}</c:strRef></c:cat>'
    sers, col_i = "", 1
    for k, s in enumerate(series):
        col = s.get("colour") or PALETTE[k % len(PALETTE)]
        L = _col(col_i)
        col_i += 1 + (s.get("err_lo") is not None) + (s.get("err_hi") is not None)
        dpts = ""
        for i, pc in enumerate(s.get("point_colours") or []):
            dpts += (f'<c:dPt><c:idx val="{i}"/><c:invertIfNegative val="0"/><c:bubble3D val="0"/><c:spPr>'
                     f'<a:solidFill><a:srgbClr val="{pc}"/></a:solidFill></c:spPr></c:dPt>')
        dl = (f'<c:dLbls><c:numFmt formatCode="{escape(label_fmt)}" sourceLinked="0"/><c:spPr><a:noFill/><a:ln>'
              f'<a:noFill/></a:ln></c:spPr>{_txpr(650, INK)}<c:dLblPos val="outEnd"/><c:showLegendKey val="0"/>'
              '<c:showVal val="1"/><c:showCatName val="0"/><c:showSerName val="0"/><c:showPercent val="0"/>'
              '<c:showBubbleSize val="0"/></c:dLbls>') if labels else ""
        err = ""
        if s.get("err_lo") is not None and s.get("err_hi") is not None:
            plus = [hi - v if _num(hi) != "" and _num(v) != "" else None for v, hi in zip(s["values"], s["err_hi"])]
            minus = [v - lo if _num(lo) != "" and _num(v) != "" else None for v, lo in zip(s["values"], s["err_lo"])]
            lit = lambda vals: (f'<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{n}"/>'
                                + "".join(f'<c:pt idx="{i}"><c:v>{_num(v)}</c:v></c:pt>'
                                          for i, v in enumerate(vals) if _num(v) != "") + "</c:numLit>")
            err = (f'<c:errBars><c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>'
                   f'<c:plus>{lit(plus)}</c:plus><c:minus>{lit(minus)}</c:minus><c:spPr>{_ln("4B5563", 0.9)}'
                   f'</c:spPr></c:errBars>')
        sers += (f'<c:ser><c:idx val="{k}"/><c:order val="{k}"/><c:tx><c:strRef><c:f>Sheet1!${L}$1</c:f>'
                 f'{_strcache([s["name"]])}</c:strRef></c:tx><c:spPr><a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
                 f'<a:ln><a:noFill/></a:ln></c:spPr><c:invertIfNegative val="0"/>{dpts}{dl}{err}{cat_xml}'
                 f'<c:val><c:numRef><c:f>Sheet1!${L}$2:${L}${n + 1}</c:f>{_cache(s["values"])}</c:numRef></c:val></c:ser>')
    cat_pos, val_pos = ("l", "b") if horizontal else ("b", "l")
    cat_ax = _axis(8001, 8002, cat_pos, None, grid=False, kind="cat", cross_at=cross_at,
                   tick_labels="low")   # labels at the chart edge, clear of bars that start at a non-zero value
    cat_ax = cat_ax.replace(_txpr(750), _txpr(cat_font), 1)
    cat_ax = cat_ax.replace('<c:majorTickMark val="out"/>', '<c:majorTickMark val="none"/>')
    val_ax = _axis(8002, 8001, val_pos, value_title, *value_range, fmt=fmt, log=log).replace(
        '<c:crossBetween val="midCat"/>', '<c:crossBetween val="between"/>')
    plot = (f'<c:barChart><c:barDir val="{"bar" if horizontal else "col"}"/><c:grouping val="clustered"/>'
            f'<c:varyColors val="0"/>{sers}<c:gapWidth val="{gap}"/><c:overlap val="-5"/>'
            '<c:axId val="8001"/><c:axId val="8002"/></c:barChart>' + cat_ax + val_ax)
    return _wrap(title, plot, legend), _xlsx(fill)


_SHAPE_IDS = [100000]


def new_group(width, height):
    """A shape group whose shape ids do not collide with any other group in the document."""
    _SHAPE_IDS[0] += 1000
    return Group(width, height, _SHAPE_IDS[0])


# ------------------------------------------------------------------------------------------- placement
class Charts:
    """Collects chart and shape drawings for one document, then writes them in place of marker paragraphs."""

    def __init__(self):
        """Start with no pending figures."""
        self.pending = {}      # marker -> list of panels: ("chart", xml, xlsx, w, h, name) | ("shapes", Group, name)
        self.n = 0

    def marker(self, panels):
        """Remember a figure's panels and return the text marker that stands for it in the document."""
        self.n += 1
        key = f"[[NATIVE-FIGURE-{self.n:03d}]]"
        self.pending[key] = panels
        return key

    def write(self, path):
        """Replace every figure marker in the saved document with its native charts and shapes."""
        import re
        pkg = Package(Path(path))
        pkg.ensure_group_namespaces()
        doc_pr = 5000
        rid_n = 0
        for key, panels in self.pending.items():
            runs = []
            for j, p in enumerate(panels):
                doc_pr += 1
                if p[0] == "chart":
                    _, xml, xlsx, w, h, name = p
                    rid_n += 1
                    rid = f"rIdNativeChart{rid_n}"
                    pkg.add_chart(xml, xlsx, rid)
                    runs.append(f"<w:r>{chart_inline(rid, doc_pr, name, w, h)}</w:r>")
                else:
                    _, grp, name = p
                    drawing = grp.drawing(doc_pr, name)
                    runs.append(f"<w:r>{drawing}</w:r>")
                if j < len(panels) - 1:
                    runs.append('<w:r><w:t xml:space="preserve">  </w:t></w:r>')
            para = ('<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>'
                    f'</w:pPr>{"".join(runs)}</w:p>')
            pat = re.compile(r"<w:p(?:\s[^>]*)?>(?:(?!</w:p>).)*?" + re.escape(key) + r"(?:(?!</w:p>).)*?</w:p>", re.S)
            pkg.doc, k = pat.subn(lambda _m: para, pkg.doc, count=1)
            assert k == 1, f"marker {key} not found"
        pkg.save()
