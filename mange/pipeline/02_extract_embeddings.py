#!/usr/bin/env python3
"""Extract CLIP / BioCLIP image and text embeddings for the mange study.

Outputs (under work/mange_embeddings/):
    <model>_images.npz   image ids + L2-normalised image features
    <model>_text.json    prompt bank + normalised text vectors
    <model>_meta.json    model metadata

Usage (from the repository root):
    python mange/pipeline/02_extract_embeddings.py --model clip_vitb32
    python mange/pipeline/02_extract_embeddings.py --model bioclip_v1
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mange/data"

MODELS = {
    "clip_vitb32": dict(kind="clip", name="ViT-B-32", pretrained="openai", short="CLIP ViT-B/32"),
    "bioclip_v1": dict(kind="hf", name="hf-hub:imageomics/bioclip", pretrained=None, short="BioCLIP ViT-B/16"),
}

MANGE_PROMPTS = [
    "a photo of a coyote or fox with sarcoptic mange",
    "a photo of a wild canid with mange and patchy hair loss",
    "a photo of a wild canid with crusty, thickened skin",
    "a photo of a fox or coyote with a severe skin disease",
    "a photo of a wild canid with an infected skin lesion and fur loss",
    "a photo of a scabby, hairless wild canid",
]
CONTROL_PROMPTS = [
    "a photo of a healthy coyote or fox with full fur",
    "a photo of a wild canid with normal skin and a thick coat",
    "a photo of a healthy fox or coyote in the wild",
    "a photo of a wild canid with intact, unbroken skin",
    "a photo of a normal, healthy animal",
    "a photo of a wild canid with no skin disease",
]
SINGLE_MANGE = "a photo of a wild canid with sarcoptic mange"
SINGLE_CONTROL = "a photo of a healthy wild canid with full fur"

# Exploratory style prompts (not used for the main score).
STYLE_PROMPTS = {
    "closeup_skin": [
        "a close-up photo of an animal's skin or bare patch of fur",
        "a close photo that fills the frame with an animal's body",
    ],
    "whole_animal_habitat": [
        "a distant photo of a whole animal in its habitat",
        "a wide wildlife photograph of an animal in a landscape",
    ],
}


class ImageTable(Dataset):
    def __init__(self, df: pd.DataFrame, preprocess):
        self.df = df.reset_index(drop=True)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        path = DATA / self.df.loc[index, "filename"]
        with Image.open(path) as image:
            image = image.convert("RGB")
            tensor = self.preprocess(image)
        return tensor, index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache", default=str(ROOT / "work/hf_cache"))
    args = parser.parse_args()

    torch.set_num_threads(4)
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

    df = pd.read_csv(DATA / "mange_metadata.csv")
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
        "mange_ensemble": MANGE_PROMPTS,
        "control_ensemble": CONTROL_PROMPTS,
        "single_mange": [SINGLE_MANGE],
        "single_control": [SINGLE_CONTROL],
    }
    for key, prompts in STYLE_PROMPTS.items():
        prompt_bank[f"style_{key}"] = prompts

    text_out = {}
    for key, prompts in prompt_bank.items():
        tokens = tokenizer(prompts)
        emb = model.encode_text(tokens)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        text_out[key] = {"prompts": prompts, "embeddings": emb.float().numpy().tolist()}

    out_dir = ROOT / "work/mange_embeddings"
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
    }
    (out_dir / f"{args.model}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
