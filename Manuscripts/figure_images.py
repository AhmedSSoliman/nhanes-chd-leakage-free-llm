"""Save a manuscript twice: with figures as images (main file) and with editable native figures (second file).

Some Word editors cannot read native charts and shapes and replace them with broken pictures when they save, so the
main file holds 300 dpi images. The images are renderings of the same native figures: each one is placed on its own page,
converted to PDF by LibreOffice, turned into PNG by pdftoppm and cropped. Both files therefore show the same numbers.

Tools: LibreOffice and pdftoppm. Set CHD_SOFFICE and CHD_PDFTOPPM if they are not where this script looks.
"""
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from PIL import Image, ImageChops

from chd_wordcharts import Charts

DPI = 300
SOFFICE = os.getenv("CHD_SOFFICE") or shutil.which("soffice") or "/apps/libreoffice/25.8.3.2/bin/libreoffice"
PDFTOPPM = os.getenv("CHD_PDFTOPPM") or shutil.which("pdftoppm") or \
    "apptainer exec -B /tmp /apps/ubuntu/24.04/container pdftoppm"


TEXT_WIDTH = 6.7          # inches between the manuscript margins
MAX_CHARTS = 12           # LibreOffice caches 20 embedded charts; past that it draws squashed ones with missing labels
MAX_HEIGHT = 8.6          # tallest image that leaves room for its caption on one page


def panel_rows(panels) -> list:
    """Group a figure's panels into the rows they form on the page, so a tall figure can continue on the next page."""
    rows, used = [], 0.0
    for p in panels:
        w = p[3] if p[0] == "chart" else p[1].w
        if rows and used + w <= TEXT_WIDTH:
            rows[-1].append(p)
            used += w
        else:
            rows.append([p])
            used = w
    return rows


def render(pending: dict, tmp: Path) -> dict:
    """Images of every figure, rendered in batches of at most MAX_CHARTS charts: {marker: [png paths]}."""
    batches, count = [{}], 0
    for key, panels in pending.items():
        n = sum(p[0] == "chart" for p in panels)
        if batches[-1] and count + n > MAX_CHARTS:
            batches.append({})
            count = 0
        batches[-1][key] = panels
        count += n
    out = {}
    for i, batch in enumerate(batches):
        folder = Path(tmp) / f"batch{i}"
        folder.mkdir(exist_ok=True)
        out.update(render_batch(batch, folder))
    return out


def render_batch(pending: dict, tmp: Path) -> dict:
    """Images of every figure, one per row of panels: {marker: [png paths]}, written to the folder tmp."""
    charts = Charts()
    owner = [key for key, panels in pending.items() for row in panel_rows(panels) if charts.marker(row)]
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Inches(0.9)      # same text width as the manuscripts, so panels wrap alike
    sec.top_margin = sec.bottom_margin = Inches(0.5)
    sec.page_height = Inches(20)                          # tall page, so no figure or page break spills over
    keys = list(charts.pending)
    for i, key in enumerate(keys):
        p = doc.add_paragraph(key)
        if i < len(keys) - 1:
            doc.add_page_break()
    path = tmp / "figures.docx"
    doc.save(str(path))
    charts.write(path)
    env = {**os.environ, "HOME": str(tmp)}                # private LibreOffice profile
    subprocess.run([SOFFICE, "--headless", "--convert-to", "pdf", "--outdir", str(tmp), str(path)], env=env, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    subprocess.run([*shlex.split(PDFTOPPM), "-r", str(DPI), "-png", str(tmp / "figures.pdf"), str(tmp / "page")],
                   check=True, stderr=subprocess.DEVNULL, timeout=300)
    pages = sorted(tmp.glob("page-*.png"))
    assert len(pages) == len(keys), f"{len(keys)} figures but {len(pages)} rendered pages"
    out = {}
    for key, f in zip(owner, pages):
        im = Image.open(f).convert("RGB")
        box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        assert box, f"empty figure for {key}"
        pad = 12
        im = im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))
        im.save(f, dpi=(DPI, DPI), optimize=True)
        out.setdefault(key, []).append(f)
    return out


def save_both(doc, charts, out: Path) -> Path:
    """Write `out` with image figures and `out.parent/editable_figures/<name>_editable.docx` with native figures."""
    out = Path(out)
    native = out.parent / "editable_figures" / f"{out.stem}_editable.docx"
    native.parent.mkdir(exist_ok=True)
    doc.save(str(native))
    charts.write(native)
    return save_images(doc, charts, out)


def save_images(doc, charts, out: Path, text_width: float = TEXT_WIDTH) -> Path:
    """Replace every figure marker in the document with its image, at most text_width inches wide, and save it to out."""
    with tempfile.TemporaryDirectory(prefix="chd_figs_", dir="/tmp") as tmp:
        left = render(charts.pending, Path(tmp))
        for p in list(doc.paragraphs):
            files = left.pop(p.text.strip(), None)
            if files is None:
                continue
            alt = " and ".join(str(x[-1]) for x in charts.pending[p.text.strip()])
            for r in list(p.runs):
                r._r.getparent().remove(r._r)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(3)
            for f in files:
                with Image.open(f) as im:
                    width = im.width / DPI
                    width *= min(1.0, text_width / width, MAX_HEIGHT * DPI / im.height)   # shrink to fit the page
                pic = p.add_run().add_picture(str(f), width=Inches(width))
                pic._inline.docPr.set("descr", alt)
        assert not left, f"figures not placed: {list(left)}"
        doc.save(str(out))
    return out
