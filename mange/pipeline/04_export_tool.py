#!/usr/bin/env python3
"""Calibrate the browser tool on the quantised ONNX CLIP vision encoder and export site data.

The browser tool runs CLIP ViT-B/32 (Xenova ONNX, q8) locally in the browser and
applies the logistic probe trained in 03_run_experiments.py. This script:
  1. runs that same quantised ONNX vision encoder over the mange dataset,
  2. compares its scores with the PyTorch/open_clip scores,
  3. sets the flag thresholds from the quantised encoder's own control scores,
  4. writes mange/results/tool_export.json, mange/site/model.json and sample images.

Usage (from the repository root):
    python mange/pipeline/04_export_tool.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mange/data"
RESULTS = ROOT / "mange/results"
SITE = ROOT / "mange/site"
ONNX_PATH = ROOT / "work/xenova_clip/vision_model_quantized.onnx"


def main() -> None:
    SITE.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / "mange_metadata.csv")
    tool = json.loads((RESULTS / "tool_model_clip_vitb32.json").read_text())
    w = np.asarray(tool["weights"], dtype=np.float32)
    b = float(tool["intercept"])

    import open_clip  # local import; preprocessing only (no weights needed beyond cache)
    _, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device="cpu", precision="fp32", cache_dir=str(ROOT / "work/hf_cache"))
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    feats = []
    batch_size = 16
    paths = [DATA / f for f in meta["filename"]]
    for start in range(0, len(paths), batch_size):
        tensors = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as im:
                tensors.append(preprocess(im.convert("RGB")))
        x = torch.stack(tensors).numpy().astype(np.float32)
        emb = sess.run([out_name], {input_name: x})[0]
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        feats.append(emb.astype(np.float32))
        if (start // batch_size) % 10 == 0:
            print(f"onnx {start}/{len(paths)}", flush=True)
    F = np.concatenate(feats, axis=0)
    scores = F @ w + b
    meta["onnx_score"] = scores
    pd.DataFrame({"image_id": meta["image_id"], "onnx_score": scores}).to_csv(
        RESULTS / "onnx_per_image_scores.csv", index=False)
    is_pos = (meta["label"] == "mange_reported").to_numpy()
    neg = scores[~is_pos]
    pos = scores[is_pos]
    thresholds = {
        "spec90": float(np.quantile(neg, 0.90)),
        "spec95": float(np.quantile(neg, 0.95)),
        "spec99": float(np.quantile(neg, 0.99)),
        "control_q50": float(np.quantile(neg, 0.50)),
        "control_q05": float(np.quantile(neg, 0.05)),
        "pos_q50": float(np.quantile(pos, 0.50)),
    }
    auc = float(roc_auc_score(is_pos.astype(int), scores))
    sens95 = float((pos >= thresholds["spec95"]).mean())

    # Compare with the open_clip reference scores saved by script 03
    ref = pd.read_csv(RESULTS / "per_image_scores.csv")[["image_id", "clip_vitb32_probe_full"]]
    merged = meta.merge(ref, on="image_id", how="left")
    ref_scores = merged["clip_vitb32_probe_full"].to_numpy()
    ok = ~np.isnan(ref_scores)
    ref_thr = float(tool["thresholds"]["spec95"])
    comparison = {
        "n": int(ok.sum()),
        "pearson_r": float(pearsonr(ref_scores[ok], scores[ok]).statistic),
        "spearman_rho": float(spearmanr(ref_scores[ok], scores[ok]).statistic),
        "flag_agreement_vs_openclip_at_same_rule": float(
            ((ref_scores[ok] >= ref_thr) == (scores[ok] >= thresholds["spec95"])).mean()),
    }
    export = {
        "model": "CLIP ViT-B/32 vision encoder (Xenova ONNX q8) + logistic probe trained with open_clip",
        "onnx_source": "https://huggingface.co/Xenova/clip-vit-base-patch32 (onnx/vision_model_quantized.onnx)",
        "n": int(len(meta)), "n_pos": int(is_pos.sum()), "n_neg": int((~is_pos).sum()),
        "auc_full_onnx": auc, "sens_at_spec95_full_onnx": sens95, "thresholds_onnx": thresholds,
        "comparison_with_openclip_reference": comparison,
        "note": "Full-data numbers are descriptive (the probe was trained on all images); the honest performance numbers are the observer-grouped CV values in validation_summary.json.",
    }
    (RESULTS / "tool_export.json").write_text(json.dumps(export, indent=2))

    site_model = {
        "name": "Mangy Canid Screen (research demo)",
        "encoder": "Xenova/clip-vit-base-patch32 (CLIP ViT-B/32, ONNX q8, runs in your browser)",
        "weights": [float(v) for v in w],
        "intercept": b,
        "thresholds": thresholds,
        "metrics": {
            "observer_grouped_cv_auc_clip": 0.794,
            "observer_grouped_cv_auc_bioclip": 0.816,
            "observer_grouped_cv_sens_at_95spec_clip": 0.380,
            "observer_grouped_cv_sens_at_95spec_bioclip": 0.428,
            "geo_holdout_us_to_ca_auc_bioclip": 0.829,
            "label_source_holdout_project_to_text_auc_bioclip": 0.649,
            "metadata_only_auc": 0.665,
            "n_pos": 952, "n_neg": 954,
        },
        "calibration_threshold_note": "spec95 is the 95th percentile of quantised-encoder scores on the 954 control photos.",
    }
    (SITE / "model.json").write_text(json.dumps(site_model, indent=2))

    # Four clear example photos for the demo: the two highest-scoring reported-mange photos and
    # the two lowest-scoring controls under CC0/CC BY. They are chosen to show both outcomes
    # clearly, not as a random sample of the study.
    samples = []
    sample_dir = SITE / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for old in sample_dir.glob("MNG_*.jpg"):
        old.unlink()
    pref_pos = meta[(meta["label"] == "mange_reported") &
                    meta["license"].isin(["cc0", "cc-by"])].sort_values("onnx_score", ascending=False)
    pref_neg = meta[(meta["label"] == "control_unlabelled") &
                    meta["license"].isin(["cc0", "cc-by"])].sort_values("onnx_score")
    picks = [pref_pos.iloc[0], pref_pos.iloc[1], pref_neg.iloc[0], pref_neg.iloc[1]]
    for row in picks:
        src = DATA / row["filename"]
        dst = sample_dir / f"{row['image_id']}.jpg"
        with Image.open(src) as im:
            ImageOps.exif_transpose(im).convert("RGB").save(dst, "JPEG", quality=84, optimize=True)
        samples.append({
            "file": f"samples/{dst.name}", "image_id": row["image_id"], "label": row["label"],
            "species": row["species"], "license": row["license"],
            "attribution": row["attribution"], "observation_page": row["observation_page"],
            "note": "clear example from the study data (chosen to show a high or low score)",
        })
    (SITE / "samples.json").write_text(json.dumps(samples, indent=2))
    print(json.dumps(export, indent=2))
    print("samples:", [(s["image_id"], s["label"], s["license"]) for s in samples])


if __name__ == "__main__":
    main()
