#!/usr/bin/env python3
"""Weak ROI proposal: tile-level CLIP heatmaps for example panels and one field image.

There are no pixel-level ground-truth boxes for most panels, so these maps are
illustrative only. They show where a zero-shot CLIP score is highest on a
sliding window; they are NOT a trained detector and no IoU is reported.

Outputs:
    results/figures/heatmap_<image_id>.jpg
    results/heatmap_tiles.csv
Usage:
    python scripts/05_heatmaps.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prompts import HEALTHY_PROMPTS, YAWS_PROMPTS  # noqa: E402

SEED = 42
TILE = 112
STRIDE = 56
MAX_SIDE = 448
EXAMPLES = ["YL_004", "YL_005", "YL_009", "YL_014", "YL_025", "LP_004"]


def tile_boxes(w, h):
    boxes = []
    for y in range(0, max(h - TILE, 0) + 1, STRIDE):
        for x in range(0, max(w - TILE, 0) + 1, STRIDE):
            boxes.append((x, y, min(x + TILE, w), min(y + TILE, h)))
    if not boxes:
        boxes = [(0, 0, w, h)]
    return boxes


def main() -> None:
    torch.set_grad_enabled(False)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu", precision="fp32", cache_dir=str(ROOT / "work/hf_cache"))
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()
    text_path = ROOT / "work/embeddings/clip_vitb32_text.json"
    if not text_path.exists():
        text_path = ROOT / "data/embeddings/clip_vitb32_text.json"
    text = json.loads(text_path.read_text())
    pos = np.asarray(text["yaws_ensemble"]["embeddings"], dtype=np.float32)
    neg = np.asarray(text["healthy_ensemble"]["embeddings"], dtype=np.float32)

    scores = pd.read_csv(ROOT / "results/per_image_scores.csv")
    top_field = scores[scores["dataset"] == "field"].sort_values("clip_vitb32_logreg_C1_full", ascending=False).iloc[0]["image_id"]
    ids = EXAMPLES + [top_field]
    manifest = pd.read_csv(ROOT / "data/derived/manifest.csv").set_index("image_id")

    fig_dir = ROOT / "results/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    rows = []
    for image_id in ids:
        path = ROOT / "data" / manifest.loc[image_id, "filename"]
        image = Image.open(path).convert("RGB")
        scale = MAX_SIDE / max(image.size)
        if scale < 1:
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
        w, h = image.size
        boxes = tile_boxes(w, h)
        batch = torch.stack([preprocess(image.crop(b)) for b in boxes])
        feats = model.encode_image(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        f = feats.float().numpy()
        tile_scores = (f @ pos.T).mean(1) - (f @ neg.T).mean(1)

        heat = np.zeros((h, w), dtype=np.float32)
        weight = np.zeros((h, w), dtype=np.float32)
        for (x0, y0, x1, y1), s in zip(boxes, tile_scores):
            heat[y0:y1, x0:x1] += s
            weight[y0:y1, x0:x1] += 1
        heat = heat / np.maximum(weight, 1)
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        peak_idx = int(np.argmax(tile_scores))
        px0, py0, px1, py1 = boxes[peak_idx]
        rows.append({"image_id": image_id, "dataset": manifest.loc[image_id, "dataset"],
                     "label": manifest.loc[image_id, "label"], "n_tiles": len(boxes),
                     "peak_tile_score": float(tile_scores.max()), "min_tile_score": float(tile_scores.min()),
                     "peak_box_xyxy": f"{px0}|{py0}|{px1}|{py1}",
                     "peak_box_center_rel": f"{(px0 + px1) / 2 / w:.2f}|{(py0 + py1) / 2 / h:.2f}"})

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), dpi=150)
        axes[0].imshow(image)
        axes[0].set_title(f"{image_id}  ({manifest.loc[image_id, 'label']})", fontsize=10)
        axes[0].axis("off")
        axes[1].imshow(image)
        im = axes[1].imshow(heat, cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        rect = plt.Rectangle((px0, py0), px1 - px0, py1 - py0, fill=False, edgecolor="cyan", linewidth=1.6)
        axes[1].add_patch(rect)
        axes[1].set_title("Tile CLIP score (cyan = peak tile)", fontsize=10)
        axes[1].axis("off")
        cb = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.02)
        cb.set_label("min-max scaled score", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        fig.suptitle("Weak ROI proposal, not a trained detector and not quantitative localization", fontsize=8.5, y=0.02)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(fig_dir / f"heatmap_{image_id}.jpg", bbox_inches="tight")
        plt.close(fig)
        print(f"done {image_id}: {len(boxes)} tiles, peak={tile_scores.max():.3f}", flush=True)

    pd.DataFrame(rows).to_csv(ROOT / "results/heatmap_tiles.csv", index=False)


if __name__ == "__main__":
    main()
