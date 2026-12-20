#!/usr/bin/env python3
"""Render paper/paper.md to paper/paper.pdf with PyMuPDF Story.

Images are read from paper/figures (copied from results/figures by this script).
Usage: python scripts/09_build_pdf.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import markdown_it
import pymupdf
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIG_SRC = ROOT / "results/figures"
FIG_DST = PAPER / "figures"

CSS = """
body { font-family: 'Times New Roman', serif; font-size: 10pt; line-height: 1.32; color: #000; }
h1 { font-size: 17pt; font-weight: bold; text-align: center; margin: 0 0 4pt 0; line-height: 1.2; }
h2 { font-size: 12.5pt; font-weight: bold; margin: 14pt 0 4pt 0; }
h3 { font-size: 10.5pt; font-weight: bold; font-style: italic; margin: 10pt 0 3pt 0; }
p { margin: 4pt 0; text-align: justify; }
ul, ol { margin: 3pt 0 3pt 16pt; padding-left: 12pt; }
li { margin: 2pt 0; text-align: justify; }
blockquote { margin: 6pt 18pt; font-style: italic; }
code { font-family: monospace; font-size: 8.6pt; }
pre { font-family: monospace; font-size: 8pt; background-color: #f5f5f5; padding: 5pt; }
img { margin-top: 8pt; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 4pt 0 8pt 0; }
th, td { border: none; border-bottom: 0.5pt solid #bbb; padding: 2.5pt 4pt; vertical-align: top; text-align: left; }
th { border-top: 1pt solid #000; border-bottom: 0.75pt solid #000; font-weight: bold; }
hr { border: none; border-top: 0.5pt solid #999; }
"""


def main() -> None:
    FIG_DST.mkdir(parents=True, exist_ok=True)
    wanted = [
        "fig1_feasibility.png", "fig2_field_composition.png", "fig3_score_distributions.png",
        "fig4_roc.png", "fig5_metrics_summary.png", "fig6_confounding.png",
        "fig7_prompt_heatmaps.png", "fig8_map.png", "fig9_spatial_coverage.png",
        "fig10_heatmap_montage.jpg",
    ]
    # Store figures as JPEG (smaller PDF and repository) and point the paper at them.
    from PIL import Image
    md_text = (PAPER / "paper.md").read_text()
    for name in wanted:
        jpg = Path(name).with_suffix(".jpg").name
        with Image.open(FIG_SRC / name) as im:
            im = im.convert("RGB")
            if im.width > 1700:
                im = im.resize((1700, round(im.height * 1700 / im.width)), Image.LANCZOS)
            im.save(FIG_DST / jpg, "JPEG", quality=86, optimize=True)
        md_text = md_text.replace(f"figures/{name}", f"figures/{jpg}")

    parser = markdown_it.MarkdownIt("commonmark").enable("table")
    body = parser.render(md_text)
    html = f"<html><body>{body}</body></html>"

    story = pymupdf.Story(html=html, user_css=CSS, archive=pymupdf.Archive(str(PAPER)))
    out_pdf = PAPER / "paper.pdf"
    writer = pymupdf.DocumentWriter(str(out_pdf))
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
    doc = pymupdf.open(str(out_pdf))
    for i, page in enumerate(doc):
        page.insert_text((page.rect.width / 2 - 3, page.rect.height - 24), str(i + 1),
                         fontname="tiro", fontsize=8, color=(0, 0, 0))
    doc.save(str(out_pdf), incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)
    doc.close()
    reader = PdfReader(str(out_pdf))
    print(f"wrote {out_pdf} ({out_pdf.stat().st_size/1024:.0f} KB, {len(reader.pages)} pages)")


if __name__ == "__main__":
    main()
