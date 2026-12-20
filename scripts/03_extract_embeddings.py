#!/usr/bin/env python3
"""Extract image and text embeddings with CLIP ViT-B/32 or BioCLIP (ViT-B/16).

Outputs:
    work/embeddings/<model>_images.npz  (image ids + L2-normalised features)
    work/embeddings/<model>_text.json   (prompt -> normalised text vector)
    data/derived/manifest.csv           (image table used by all models)

Usage:
    python scripts/03_extract_embeddings.py --model clip_vitb32
    python scripts/03_extract_embeddings.py --model bioclip_v1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prompts import HEALTHY_PROMPTS, SINGLE_HEALTHY, SINGLE_YAWS, SOURCE_PROMPTS, YAWS_PROMPTS  # noqa: E402

MODELS = {
    "clip_vitb32": dict(kind="clip", name="ViT-B-32", pretrained="openai", short="CLIP ViT-B/32"),
    "bioclip_v1": dict(kind="hf", name="hf-hub:imageomics/bioclip", pretrained=None, short="BioCLIP ViT-B/16"),
}


class ImageTable(Dataset):
    def __init__(self, df: pd.DataFrame, preprocess):
        self.df = df.reset_index(drop=True)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        path = ROOT / "data" / self.df.loc[index, "filename"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.preprocess(image)
        return tensor, index


def build_manifest() -> pd.DataFrame:
    field = pd.read_csv(ROOT / "data/field/field_metadata.csv")
    lesions = pd.read_csv(ROOT / "data/lesions/lesion_metadata.csv")
    field = field.assign(dataset="field", source_key="inat", legible_label="field_unlabelled")
    lesions = lesions.assign(dataset=np.where(lesions["label"] == "yaws_like", "yaws", "leprosy"),
                             legible_label=lesions["label"])
    cols = ["image_id", "filename", "dataset", "legible_label", "label", "species", "country",
            "site", "setting", "body_site", "group_id", "source_key", "credit", "license",
            "source_url", "observer", "latitude", "longitude", "observed_on"]
    out = pd.concat([lesions.reindex(columns=cols), field.reindex(columns=cols)], ignore_index=True)
    # Stable order: positives first, then field images.
    out["_order"] = out["dataset"].map({"yaws": 0, "leprosy": 1, "field": 2})
    out = out.sort_values(["_order", "image_id"]).drop(columns="_order").reset_index(drop=True)
    dest = ROOT / "data/derived"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest / "manifest.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", default=str(ROOT / "work/hf_cache"))
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    spec = MODELS[args.model]
    started = time.time()
    if spec["kind"] == "clip":
        model, _, preprocess = open_clip.create_model_and_transforms(
            spec["name"], pretrained=spec["pretrained"], device="cpu", precision="fp32", cache_dir=args.cache
        )
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            spec["name"], device="cpu", precision="fp32", cache_dir=args.cache
        )
    tokenizer = open_clip.get_tokenizer(spec["name"])
    model.eval()
    print(f"loaded {spec['short']} in {time.time() - started:.1f}s", flush=True)

    df = build_manifest()
    loader = DataLoader(ImageTable(df, preprocess), batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers)
    features = []
    t0 = time.time()
    for step, (batch, _) in enumerate(loader, 1):
        feat = model.encode_image(batch)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        features.append(feat.float().numpy())
        if step % 10 == 0 or step == len(loader):
            print(f"batch {step}/{len(loader)} elapsed={time.time() - t0:.0f}s", flush=True)
    image_features = np.concatenate(features, axis=0)

    prompt_bank = {
        "yaws_ensemble": YAWS_PROMPTS,
        "healthy_ensemble": HEALTHY_PROMPTS,
        "single_yaws": [SINGLE_YAWS],
        "single_healthy": [SINGLE_HEALTHY],
    }
    for key, prompts in SOURCE_PROMPTS.items():
        prompt_bank[f"source_{key}"] = prompts

    text_out = {}
    for key, prompts in prompt_bank.items():
        tokens = tokenizer(prompts)
        emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        text_out[key] = {"prompts": prompts, "embeddings": emb.float().numpy().tolist()}

    out_dir = ROOT / "work/embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{args.model}_images.npz",
                        image_ids=df["image_id"].to_numpy(),
                        features=image_features.astype(np.float16))
    (out_dir / f"{args.model}_text.json").write_text(json.dumps(text_out))
    meta = {
        "model": args.model,
        "display_name": spec["short"],
        "images": int(len(df)),
        "feature_dim": int(image_features.shape[1]),
        "embedding_seconds": round(time.time() - t0, 1),
        "cache": args.cache,
    }
    (out_dir / f"{args.model}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
