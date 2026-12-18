"""Helpers for native, editable Word figures: grouped shapes (wpg/wps) and charts with an embedded workbook.

Style matches the figures already in the SciData and Nature manuscripts (Arial, slate inks, 1.25 pt lines).
All coordinates are in inches; EMU conversion is internal.
"""
import io
import re
import zipfile
from xml.sax.saxutils import escape

import openpyxl

EMU = 914400
INK, SUB, AXIS, GRID = "1F2937", "374151", "9CA3AF", "E5E7EB"
NS_WPG = 'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"'
NS_WPS = 'xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"'


def e(v):
    """Inches to EMU (the unit used by Office drawing XML)."""
    return int(round(v * EMU))


# ------------------------------------------------------------------------------------------- shapes
class Group:
    """A drawing canvas of boxes, text and arrows saved as one editable Word shape group."""
    def __init__(self, width, height, first_id):
        """Canvas of width x height inches; shape ids start after first_id."""
        self.w, self.h, self.nid, self.items = width, height, first_id, []

    def _id(self):
        """Next unique shape id within the document."""
        self.nid += 1
        return self.nid

    @staticmethod
    def _para(text, sz=6.5, color=SUB, bold=False, italic=False, align="center", after=0):
        """One text paragraph inside a shape, with size, colour, weight and alignment."""
        b = "<w:b/><w:bCs/>" if bold else ""
        i = "<w:i/><w:iCs/>" if italic else ""
        hs = int(round(sz * 2))
        return (f'<w:p><w:pPr><w:spacing w:before="0" w:after="{after}" w:line="228" w:lineRule="auto"/>'
                f'<w:ind w:left="0" w:right="0" w:firstLine="0"/><w:jc w:val="{align}"/></w:pPr><w:r><w:rPr>'
                f'<w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial" w:eastAsia="Arial"/>{b}{i}'
                f'<w:color w:val="{color}"/><w:sz w:val="{hs}"/><w:szCs w:val="{hs}"/></w:rPr>'
                f'<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>')

    def box(self, x, y, w, h, lines, fill="FFFFFF", line="4B5563", geom="roundRect", dash=None,
            anchor="ctr", align="center", lw=1.25):
        """lines: list of (text, dict(sz=, color=, bold=, italic=)). fill/line None = none."""
        sid = self._id()
        fill_x = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        d = f'<a:prstDash val="{dash}"/>' if dash else ""
        ln_x = (f'<a:ln w="{int(lw * 12700)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill>{d}</a:ln>'
                if line else "<a:ln><a:noFill/></a:ln>")
        av = '<a:avLst><a:gd name="adj" fmla="val 10000"/></a:avLst>' if geom == "roundRect" else "<a:avLst/>"
        paras = "".join(self._para(t, align=align, **st) for t, st in lines) or self._para("")
        self.items.append(
            f'<wps:wsp><wps:cNvPr id="{sid}" name="Shape {sid}"/><wps:cNvSpPr/><wps:spPr><a:xfrm>'
            f'<a:off x="{e(x)}" y="{e(y)}"/><a:ext cx="{e(w)}" cy="{e(h)}"/></a:xfrm><a:prstGeom prst="{geom}">{av}'
            f'</a:prstGeom>{fill_x}{ln_x}</wps:spPr><wps:txbx><w:txbxContent>{paras}</w:txbxContent></wps:txbx>'
            f'<wps:bodyPr rot="0" vert="horz" wrap="square" lIns="45720" tIns="27432" rIns="45720" bIns="27432" '
            f'anchor="{anchor}" anchorCtr="0"><a:noAutofit/></wps:bodyPr></wps:wsp>')

    def text(self, x, y, w, h, lines, align="center", anchor="ctr"):
        """Text box without fill or border."""
        self.box(x, y, w, h, lines, fill=None, line=None, geom="rect", align=align, anchor=anchor)

    def arrow(self, x1, y1, x2, y2, color="4B5563", dash=None, head=True, lw=1.25):
        """Straight connector from (x1, y1) to (x2, y2), with an optional arrow head and dash."""
        sid = self._id()
        flip = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
        d = f'<a:prstDash val="{dash}"/>' if dash else ""
        tail = '<a:tailEnd type="triangle" w="med" len="med"/>' if head else ""
        self.items.append(
            f'<wps:wsp><wps:cNvPr id="{sid}" name="Connector {sid}"/><wps:cNvCnPr/><wps:spPr><a:xfrm{flip}>'
            f'<a:off x="{e(min(x1, x2))}" y="{e(min(y1, y2))}"/><a:ext cx="{e(abs(x2 - x1))}" cy="{e(abs(y2 - y1))}"/>'
            f'</a:xfrm><a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom><a:ln w="{int(lw * 12700)}">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{d}{tail}</a:ln></wps:spPr><wps:bodyPr/></wps:wsp>')

    def drawing(self, doc_pr_id, name):
        """The group as inline drawing XML, ready to place in a paragraph."""
        W, H = e(self.w), e(self.h)
        return (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{W}" cy="{H}"/>'
                f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{doc_pr_id}" name="{escape(name)}" '
                f'descr="{escape(name)} (editable shapes)"/><wp:cNvGraphicFramePr/>'
                f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f'<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"><wpg:wgp>'
                f'<wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{W}" cy="{H}"/>'
                f'<a:chOff x="0" y="0"/><a:chExt cx="{W}" cy="{H}"/></a:xfrm></wpg:grpSpPr>{"".join(self.items)}'
                f'</wpg:wgp></a:graphicData></a:graphic></wp:inline></w:drawing>')


# ------------------------------------------------------------------------------------------- charts
def _rich(text, sz, bold=False):
    """Rich text XML for a chart or axis title (Arial, given size, optional bold)."""
    b = ' b="1"' if bold else ' b="0"'
    return (f'<c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="{sz}"{b}/></a:pPr><a:r>'
            f'<a:rPr lang="en-US" sz="{sz}"{b}><a:solidFill><a:srgbClr val="{INK}"/></a:solidFill>'
            f'<a:latin typeface="Arial"/></a:rPr><a:t>{escape(text)}</a:t></a:r></a:p></c:rich></c:tx>')


def _txpr(sz, col=SUB):
    """Text-properties XML (size and colour) for chart labels."""
    return (f'<c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="{sz}" b="0"><a:solidFill>'
            f'<a:srgbClr val="{col}"/></a:solidFill><a:latin typeface="Arial"/><a:cs typeface="Arial"/>'
            f'</a:defRPr></a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr>')


def _col(i):
    """Spreadsheet column letter for a zero-based index below 26."""
    return chr(ord("A") + i)


def bar_chart(title, categories, series, y_title, y_max=None, num_fmt="0%", label_fmt="0.0%", lines=None,
              y_min=0, labels=True):
    """Clustered column chart. series: list of (name, values, colour); lines: optional (name, values, colour)
    drawn as dashed reference lines on the same axes. Returns (chart xml, xlsx bytes)."""
    lines = lines or []
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append([""] + [s[0] for s in series] + [ln[0] for ln in lines])
    for i, c in enumerate(categories):
        ws.append([c] + [s[1][i] for s in series] + [ln[1][i] for ln in lines])
    n = len(categories)
    cat = (f'<c:cat><c:strRef><c:f>Sheet1!$A$2:$A${n + 1}</c:f><c:strCache><c:ptCount val="{n}"/>'
           + "".join(f'<c:pt idx="{i}"><c:v>{escape(c)}</c:v></c:pt>' for i, c in enumerate(categories))
           + "</c:strCache></c:strRef></c:cat>")
    sers = ""
    for k, (name, vals, colour) in enumerate(series):
        L = _col(k + 1)
        pts = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vals))
        sers += (f'<c:ser><c:idx val="{k}"/><c:order val="{k}"/><c:tx><c:strRef><c:f>Sheet1!${L}$1</c:f><c:strCache>'
                 f'<c:ptCount val="1"/><c:pt idx="0"><c:v>{escape(name)}</c:v></c:pt></c:strCache></c:strRef></c:tx>'
                 f'<c:spPr><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill><a:ln><a:noFill/></a:ln></c:spPr>'
                 f'<c:invertIfNegative val="0"/>' + (f'<c:dLbls><c:numFmt formatCode="{label_fmt}" sourceLinked="0"/>'
                 f'<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>{_txpr(650, INK)}<c:dLblPos val="outEnd"/>'
                 f'<c:showLegendKey val="0"/><c:showVal val="1"/><c:showCatName val="0"/><c:showSerName val="0"/>'
                 f'<c:showPercent val="0"/><c:showBubbleSize val="0"/></c:dLbls>' if labels else '') + f'{cat}<c:val><c:numRef>'
                 f'<c:f>Sheet1!${L}$2:${L}${n + 1}</c:f><c:numCache><c:formatCode>General</c:formatCode>'
                 f'<c:ptCount val="{n}"/>{pts}</c:numCache></c:numRef></c:val></c:ser>')
    line_x = ""
    for j, (name, vals, colour) in enumerate(lines):
        k, L = len(series) + j, _col(len(series) + j + 1)
        pts = "".join(f'<c:pt idx="{i}"><c:v>{v}</c:v></c:pt>' for i, v in enumerate(vals))
        line_x += (f'<c:ser><c:idx val="{k}"/><c:order val="{k}"/><c:tx><c:strRef><c:f>Sheet1!${L}$1</c:f><c:strCache>'
                   f'<c:ptCount val="1"/><c:pt idx="0"><c:v>{escape(name)}</c:v></c:pt></c:strCache></c:strRef></c:tx>'
                   f'<c:spPr><a:ln w="15875"><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill><a:prstDash val="dash"/>'
                   f'</a:ln></c:spPr><c:marker><c:symbol val="none"/></c:marker>{cat}<c:val><c:numRef>'
                   f'<c:f>Sheet1!${L}$2:${L}${n + 1}</c:f><c:numCache><c:formatCode>General</c:formatCode>'
                   f'<c:ptCount val="{n}"/>{pts}</c:numCache></c:numRef></c:val><c:smooth val="0"/></c:ser>')
    if line_x:
        line_x = (f'<c:lineChart><c:grouping val="standard"/><c:varyColors val="0"/>{line_x}<c:marker val="1"/>'
                  '<c:axId val="8001"/><c:axId val="8002"/></c:lineChart>')
    mx = f'<c:max val="{y_max}"/>' if y_max is not None else ""
    xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
           'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
           'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
           '<c:date1904 val="0"/><c:lang val="en-US"/><c:roundedCorners val="0"/><c:chart>'
           f'<c:title>{_rich(title, 900, True)}<c:overlay val="0"/></c:title><c:autoTitleDeleted val="0"/>'
           f'<c:plotArea><c:layout/><c:barChart><c:barDir val="col"/><c:grouping val="clustered"/>'
           f'<c:varyColors val="0"/>{sers}<c:gapWidth val="80"/><c:overlap val="-10"/>'
           '<c:axId val="8001"/><c:axId val="8002"/></c:barChart>' + line_x +
           '<c:catAx><c:axId val="8001"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/>'
           '<c:axPos val="b"/><c:numFmt formatCode="General" sourceLinked="0"/><c:majorTickMark val="none"/>'
           f'<c:minorTickMark val="none"/><c:tickLblPos val="nextTo"/><c:spPr><a:ln w="9525"><a:solidFill>'
           f'<a:srgbClr val="{AXIS}"/></a:solidFill></a:ln></c:spPr>{_txpr(750)}<c:crossAx val="8002"/>'
           '<c:crosses val="autoZero"/><c:auto val="1"/><c:lblAlgn val="ctr"/><c:lblOffset val="100"/></c:catAx>'
           f'<c:valAx><c:axId val="8002"/><c:scaling><c:orientation val="minMax"/>{mx}<c:min val="{y_min}"/></c:scaling>'
           f'<c:delete val="0"/><c:axPos val="l"/><c:majorGridlines><c:spPr><a:ln w="6350"><a:solidFill>'
           f'<a:srgbClr val="{GRID}"/></a:solidFill></a:ln></c:spPr></c:majorGridlines>'
           f'<c:title>{_rich(y_title, 800)}<c:overlay val="0"/></c:title>'
           f'<c:numFmt formatCode="{num_fmt}" sourceLinked="0"/><c:majorTickMark val="out"/>'
           f'<c:minorTickMark val="none"/><c:tickLblPos val="nextTo"/><c:spPr><a:ln w="9525"><a:solidFill>'
           f'<a:srgbClr val="{AXIS}"/></a:solidFill></a:ln></c:spPr>{_txpr(750)}<c:crossAx val="8001"/>'
           '<c:crosses val="autoZero"/><c:crossBetween val="between"/></c:valAx>'
           '<c:spPr><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr></c:plotArea>'
           f'<c:legend><c:legendPos val="t"/><c:overlay val="0"/>{_txpr(750)}</c:legend>'
           '<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart>'
           '<c:spPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:ln><a:noFill/></a:ln></c:spPr>'
           f'{_txpr(800)}<c:externalData r:id="rId1"><c:autoUpdate val="0"/></c:externalData></c:chartSpace>')
    buf = io.BytesIO()
    wb.save(buf)
    return xml, buf.getvalue()


def chart_inline(rid, doc_pr_id, name, w, h):
    """Inline drawing XML that places chart rid in the text at the given size in inches."""
    return (f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{e(w)}" cy="{e(h)}"/>'
            f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{doc_pr_id}" name="{escape(name)}" '
            f'descr="{escape(name)} (editable chart)"/><wp:cNvGraphicFramePr/>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart">'
            f'<c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" '
            f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="{rid}"/>'
            f'</a:graphicData></a:graphic></wp:inline></w:drawing>')


# ------------------------------------------------------------------------------------------- package
class Package:
    """In-memory docx: add charts, ensure namespaces, write back atomically."""

    def __init__(self, path):
        """Open a .docx as a set of zip parts that can be edited in memory."""
        self.path = path
        z = zipfile.ZipFile(path)
        self.parts = {n: z.read(n) for n in z.namelist()}
        self.infos = {n: z.getinfo(n) for n in z.namelist()}
        z.close()
        self.doc = self.parts["word/document.xml"].decode()

    def ensure_group_namespaces(self):
        """Declare the shape-group namespaces on the document root if they are missing."""
        head_end = self.doc.find(">", self.doc.find("<w:document"))
        head = self.doc[:head_end]
        add = [ns for ns in (NS_WPG, NS_WPS) if ns.split("=")[0] not in head]
        if add:
            self.doc = self.doc[:head_end] + " " + " ".join(add) + self.doc[head_end:]

    def next_chart_number(self):
        """Number for the next chart part (one more than the highest already in the package)."""
        nums = [int(m) for n in self.parts for m in re.findall(r"^word/charts/chart(\d+)\.xml$", n)]
        return max(nums, default=0) + 1

    def add_chart(self, chart_xml, xlsx, rid):
        """Add a chart part, its embedded workbook and their relationships to the package."""
        k = self.next_chart_number()
        self.parts[f"word/charts/chart{k}.xml"] = chart_xml.encode() if isinstance(chart_xml, str) else chart_xml
        self.parts[f"word/embeddings/Microsoft_Excel_Worksheet{k}.xlsx"] = xlsx
        self.parts[f"word/charts/_rels/chart{k}.xml.rels"] = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.'
            'openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.'
            'openxmlformats.org/officeDocument/2006/relationships/package" '
            f'Target="../embeddings/Microsoft_Excel_Worksheet{k}.xlsx"/></Relationships>').encode()
        rels = self.parts["word/_rels/document.xml.rels"].decode()
        assert f'Id="{rid}"' not in rels, rid
        rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/'
                            f'officeDocument/2006/relationships/chart" Target="charts/chart{k}.xml"/></Relationships>')
        self.parts["word/_rels/document.xml.rels"] = rels.encode()
        ct = self.parts["[Content_Types].xml"].decode()
        if 'Extension="xlsx"' not in ct:
            ct = ct.replace("<Default ", '<Default Extension="xlsx" ContentType="application/vnd.openxmlformats-'
                            'officedocument.spreadsheetml.sheet"/><Default ', 1)
        ct = ct.replace("</Types>", f'<Override PartName="/word/charts/chart{k}.xml" ContentType="application/'
                        'vnd.openxmlformats-officedocument.drawingml.chart+xml"/></Types>')
        self.parts["[Content_Types].xml"] = ct.encode()
        return k

    def save(self):
        """Write the package back to its .docx path (via a temporary file, then replace)."""
        self.parts["word/document.xml"] = self.doc.encode()
        tmp = self.path.with_suffix(".tmp.docx")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for n, data in self.parts.items():
                z.writestr(self.infos.get(n, zipfile.ZipInfo(n)), data, compress_type=zipfile.ZIP_DEFLATED)
        tmp.replace(self.path)


def figure_paragraph(drawing_xml, after=120):
    """Centred paragraph that holds one drawing and stays with the caption that follows it."""
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="{after}"/><w:jc w:val="center"/></w:pPr>'
            f'<w:r>{drawing_xml}</w:r></w:p>')
