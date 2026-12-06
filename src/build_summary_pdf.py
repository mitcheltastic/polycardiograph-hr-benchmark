"""Phase 4: 06_reports/RESULTS_SUMMARY.md -> 06_reports/RESULTS_SUMMARY.pdf (supervisor hand-out).

Times New Roman, all-black text, A4. Adds a title block (author, date, supervisor) and two figures
(nested Bland-Altman, channel-selection frequency) before Table 2. Supports the markdown subset the
summary uses: '#'/'##' headings, paragraphs, '>' quotes, numbered lists with '-' sub-bullets, '-' lists,
pipe tables, **bold**, *italic*, `code` (rendered as plain text) and Unicode superscripts.
Read-only over results; nothing is re-estimated.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from . import config as C

log = logging.getLogger(__name__)

MD_PATH = C.REPORTS / "RESULTS_SUMMARY.md"
PDF_PATH = C.REPORTS / "RESULTS_SUMMARY.pdf"
AUTHOR = "Mitchel Mohamad Affandi"
SUPERVISOR = "Ms. Yunendah"
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"

# figures inserted just before the section with this heading: (file in 05_results/figures, width cm, caption)
FIGURES = {
    "Main results (Table 2)": [
        ("phase3b_bland_altman_nested_headline.png", 15.0,
         "Figure 1. Bland–Altman plot of the ECG-free nested headline: "
         "estimated minus reference heart rate per 10-s window, with bias and "
         "95% limits of agreement (−4.16 to +4.35 bpm)."),
        ("phase3b_nested_selection_frequency.png", 16.5,
         "Figure 2. How often each channel was selected across the 32 "
         "nested-CV training splits."),
    ],
}
TABLE_COL_CM = [1.65, 5.55, 2.75, 1.85, 2.6, 1.9]   # Table 2 (6 columns, 16.3 of 17 cm)

K = colors.black
SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789−")
NUM_ITEM = re.compile(r"\d+\. ")


def _register_fonts() -> None:
    for name, file in [("TNR", "times.ttf"), ("TNR-B", "timesbd.ttf"), ("TNR-I", "timesi.ttf"),
                       ("TNR-BI", "timesbi.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / file)))
    addMapping("TNR", 0, 0, "TNR")
    addMapping("TNR", 1, 0, "TNR-B")
    addMapping("TNR", 0, 1, "TNR-I")
    addMapping("TNR", 1, 1, "TNR-BI")


def _styles() -> dict[str, ParagraphStyle]:
    body = ParagraphStyle("body", fontName="TNR", fontSize=10.5, leading=13.2, textColor=K, spaceAfter=4)
    return {
        "body": body,
        "h1": ParagraphStyle("h1", parent=body, fontName="TNR-B", fontSize=15, leading=18,
                             alignment=TA_CENTER, spaceAfter=6),
        "meta": ParagraphStyle("meta", parent=body, alignment=TA_CENTER, spaceAfter=1),
        "h2": ParagraphStyle("h2", parent=body, fontName="TNR-B", fontSize=12.5, leading=15,
                             spaceBefore=8, spaceAfter=4),
        "quote": ParagraphStyle("quote", parent=body, leftIndent=0.8 * cm, rightIndent=0.8 * cm,
                                spaceBefore=2, spaceAfter=6),
        "cell": ParagraphStyle("cell", parent=body, fontSize=9, leading=10.8, spaceAfter=0),
        "caption": ParagraphStyle("caption", parent=body, fontSize=9.5, leading=11.5,
                                  alignment=TA_CENTER, spaceBefore=2, spaceAfter=8),
    }


def inline(s: str) -> str:
    """Markdown inline markup -> reportlab paragraph markup."""
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![*\w])\*(?!\s)(.+?)(?<!\s)\*(?![*\w])", r"<i>\1</i>", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+",
               lambda m: '<super size="7" rise="3">' + m.group(0).translate(SUP) + "</super>", s)
    return s.replace(" × ", "\u00a0×\u00a0")


def _figure(name: str, width_cm: float, cap: str, st) -> KeepTogether:
    img = Image(str(C.FIGURES / name))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_cm * cm
    img.drawHeight = width_cm * cm * ratio
    return KeepTogether([Spacer(1, 8), img, Paragraph(cap, st["caption"])])


def _table(rows: list[list[str]], st) -> Table:
    data = [[Paragraph(f"<b>{inline(c)}</b>" if r == 0 else inline(c), st["cell"]) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in TABLE_COL_CM], repeatRows=1)
    t.setStyle(TableStyle([
        ("LINEABOVE", (0, 0), (-1, 0), 1.0, K),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, K),
        ("LINEBELOW", (0, -1), (-1, -1), 1.0, K),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, K),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _list(items: list[list], ordered: bool, st) -> ListFlowable:
    flow = []
    for text, subs in items:
        parts = [Paragraph(inline(text), st["body"])]
        if subs:
            parts.append(ListFlowable(
                [ListItem(Paragraph(inline(s), st["body"]), leftIndent=12) for s in subs],
                bulletType="bullet", start="•", leftIndent=12, bulletFontName="TNR", bulletFontSize=9))
        flow.append(ListItem(parts, leftIndent=16))
    return ListFlowable(flow, bulletType="1" if ordered else "bullet", start=1 if ordered else "•",
                        leftIndent=16, bulletFormat="%s." if ordered else None,
                        bulletFontName="TNR", bulletFontSize=10.5)


def build_story(lines: list[str], st) -> list:
    story: list = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("# "):
            # title block; the date comes from the italic line under the title
            story.append(Paragraph(inline(ln[2:]), st["h1"]))
            i += 1
            while i < len(lines) and not lines[i].strip():
                i += 1
            sub = lines[i] if i < len(lines) else ""
            m = re.search(r"\d{1,2} [A-Z][a-z]+ \d{4}", sub)
            if not m:
                raise ValueError("no date ('6 December 2026' style) in the line under the title")
            story += [Paragraph(AUTHOR, st["meta"]), Paragraph(m.group(0), st["meta"]),
                      Paragraph(f"Supervisor: {SUPERVISOR}", st["meta"])]
            if sub.startswith("*For the supervisor"):
                story.append(Spacer(1, 3))
                story.append(Paragraph("<i>Interactive details: 07_dashboard/index.html · full "
                                       "tables: 05_results/tables/paper_tables.xlsx</i>", st["meta"]))
                i += 1
            story.append(Spacer(1, 6))
            continue
        if ln.startswith("## "):
            head = ln[3:].strip()
            story += [_figure(*f, st) for f in FIGURES.get(head, [])]
            story.append(Paragraph(inline(head), st["h2"]))
            i += 1
            continue
        if ln.startswith(">"):
            story.append(Paragraph(inline(ln.lstrip("> ")), st["quote"]))
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            t = _table(rows, st)
            if story and isinstance(story[-1], Paragraph) and story[-1].style is st["h2"]:
                story[-1] = KeepTogether([story[-1], t])     # keep the heading with its table
            else:
                story.append(t)
            story.append(Spacer(1, 6))
            continue
        if NUM_ITEM.match(ln) or ln.startswith("- "):
            ordered = bool(NUM_ITEM.match(ln))
            items: list[list] = []
            while i < len(lines) and (NUM_ITEM.match(lines[i]) or lines[i].startswith("- ")
                                      or lines[i].startswith("   ")):
                cur = lines[i]
                if NUM_ITEM.match(cur) or cur.startswith("- "):
                    items.append([re.sub(r"^(\d+\.|-) ", "", cur), []])
                else:
                    items[-1][1].append(cur.strip()[2:])
                i += 1
            story.append(_list(items, ordered, st))
            continue
        story.append(Paragraph(inline(ln), st["body"]))
        i += 1
    return story


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("TNR", 9)
    canvas.setFillColor(K)
    canvas.drawCentredString(A4[0] / 2, 1.1 * cm, str(doc.page))
    canvas.restoreState()


def main(md_path: Path = MD_PATH, pdf_path: Path = PDF_PATH) -> Path:
    _register_fonts()
    st = _styles()
    story = build_story(md_path.read_text(encoding="utf-8").splitlines(), st)
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="Results summary: heart-rate estimation without ECG", author=AUTHOR)
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    log.info("wrote %s (%d pages)", pdf_path.relative_to(C.WORKSPACE), doc.page)
    if doc.page > 4:
        log.warning("summary PDF has %d pages; the hand-out limit is 4", doc.page)
    return pdf_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    main()
