#!/usr/bin/env python3
"""Render mange/mange_paper.md to mange/mange_paper.pdf with PyMuPDF Story.

Figures are converted to compact JPEG copies in mange/paper_figures/ and the
markdown image links are pointed there, so the PDF stays small.

Usage (from the repository root):
    python mange/pipeline/06_build_pdf.py
"""
from __future__ import annotations

from pathlib import Path

import markdown_it
import pymupdf
from PIL import Image
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / "mange/mange_paper.md"
PDF = ROOT / "mange/mange_paper.pdf"
FIG_SRC = ROOT / "mange/figures"
FIG_DST = ROOT / "mange/paper_figures"

CSS = """
body { font-family: 'Times New Roman', serif; font-size: 10pt; line-height: 1.32; color: #000; }
h1 { font-size: 16pt; font-weight: bold; text-align: center; margin: 0 0 4pt 0; line-height: 1.2; }
h2 { font-size: 12.5pt; font-weight: bold; margin: 14pt 0 4pt 0; }
h3 { font-size: 10.5pt; font-weight: bold; font-style: italic; margin: 10pt 0 3pt 0; }
p { margin: 4pt 0; text-align: justify; }
ul, ol { margin: 3pt 0 3pt 16pt; padding-left: 12pt; }
li { margin: 2pt 0; text-align: justify; }
blockquote { margin: 6pt 18pt; font-style: italic; }
code { font-family: monospace; font-size: 8.6pt; }
img { margin-top: 8pt; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 4pt 0 8pt 0; }
th, td { border: none; border-bottom: 0.5pt solid #bbb; padding: 2.5pt 4pt; vertical-align: top; text-align: left; }
th { border-top: 1pt solid #000; border-bottom: 0.75pt solid #000; font-weight: bold; }
hr { border: none; border-top: 0.5pt solid #999; }
"""


def main() -> None:
    FIG_DST.mkdir(parents=True, exist_ok=True)
    text = MD.read_text()
    for src in sorted(FIG_SRC.glob("fig*.png")):
        with Image.open(src) as im:
            im = im.convert("RGB")
            if im.width > 1400:
                im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
            dst = FIG_DST / (src.stem + ".jpg")
            im.save(dst, "JPEG", quality=84, optimize=True)
        text = text.replace(f"figures/{src.name}", f"paper_figures/{dst.name}")
    parser = markdown_it.MarkdownIt("commonmark").enable("table")
    body = parser.render(text)
    html = f"<html><body>{body}</body></html>"
    story = pymupdf.Story(html=html, user_css=CSS, archive=pymupdf.Archive(str(ROOT / "mange")))
    writer = pymupdf.DocumentWriter(str(PDF))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (48, 46, -48, -46)
    more = 1
    pages = 0
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages += 1
        if pages > 80:
            raise RuntimeError("PDF build did not converge")
    writer.close()
    doc = pymupdf.open(str(PDF))
    for i, page in enumerate(doc):
        page.insert_text((page.rect.width / 2 - 3, page.rect.height - 24), str(i + 1),
                         fontname="tiro", fontsize=8, color=(0, 0, 0))
    doc.save(str(PDF), incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)
    doc.close()
    reader = PdfReader(str(PDF))
    print(f"wrote {PDF} ({PDF.stat().st_size / 1024:.0f} KB, {len(reader.pages)} pages)")


if __name__ == "__main__":
    main()
