#!/usr/bin/env python3
"""Create lightweight image copies for the GitHub repository.

The working copies in results/figures and data/ are larger. This script writes
compact JPEGs to paper/figures (paper images) and docs/assets (gallery images).
Usage: python scripts/10_pack_repo_assets.py
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def save_compact(src: Path, dst: Path, max_side: int, quality: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(dst, "JPEG", quality=quality, optimize=True, progressive=True)


def main() -> None:
    assets = ROOT / "docs/assets"
    # 1) Paper figures (also copied to paper/figures)
    fig_dir = ROOT / "paper/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted((ROOT / "results/figures").glob("fig*.png")):
        save_compact(src, fig_dir / (src.stem + ".jpg"), 1400, 82)
    for src in sorted((ROOT / "results/figures").glob("fig10*")):
        save_compact(src, fig_dir / "fig10_heatmap_montage.jpg", 1400, 80)
    # 2) Gallery images in docs/assets
    for src in sorted((ROOT / "results/figures").glob("fig*")):
        if src.suffix.lower() in (".png", ".jpg"):
            pass
    for name in ["fig1_feasibility", "fig2_field_composition", "fig4_roc", "fig6_confounding", "fig8_map"]:
        save_compact(ROOT / "results/figures" / f"{name}.png", assets / f"{name}.jpg", 1400, 82)
    save_compact(ROOT / "results/figures/fig10_heatmap_montage.jpg", assets / "fig10_heatmap_montage.jpg", 1400, 80)
    # 3) Lesion panels, compact
    for src in sorted((ROOT / "data/lesions/images").glob("*.jpg")):
        save_compact(src, assets / "lesions" / src.name, 448, 72)
    # 4) Field contact sheets and top-flag examples
    save_compact(ROOT / "work/contact_field_sample.jpg", assets / "field_sample_40.jpg", 1400, 78)
    save_compact(ROOT / "work/contact_lesions.jpg", assets / "lesion_contact_sheet.jpg", 1400, 78)
    # 5) Tile heatmaps
    for src in sorted((ROOT / "results/figures").glob("heatmap_*.jpg")):
        save_compact(src, assets / "heatmaps" / src.name, 1100, 78)

    total = 0
    for p in sorted(assets.rglob("*")):
        if p.is_file():
            total += p.stat().st_size
    paper_total = sum(p.stat().st_size for p in fig_dir.glob("*") if p.is_file())
    print("docs/assets files:", sum(1 for p in assets.rglob('*') if p.is_file()), f"{total/1024/1024:.2f} MB")
    print("paper/figures files:", sum(1 for p in fig_dir.glob('*')), f"{paper_total/1024/1024:.2f} MB")
    biggest = sorted(((p.stat().st_size, p.relative_to(ROOT)) for p in assets.rglob("*") if p.is_file()), reverse=True)[:8]
    for s, p in biggest:
        print(f"  {s/1024:.0f} KB  {p}")


if __name__ == "__main__":
    main()
