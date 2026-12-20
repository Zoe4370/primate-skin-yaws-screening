#!/usr/bin/env python3
"""Evaluate zero-shot prompts, linear probes and validation protocols on the mange set.

Inputs:
    mange/data/mange_metadata.csv
    work/mange_embeddings/<model>_images.npz, <model>_text.json
    data/embeddings (yaws/leprosy embeddings for the cross-disease check)
    data/derived/manifest.csv
Outputs (mange/results/):
    per_image_scores.csv
    metrics_zero_shot.csv
    metrics_probes.csv
    prompt_sensitivity.csv
    validation_summary.json
    tool_model.json              LR weights, threshold and prompt vectors for the browser tool
    review/*.csv + review/*.jpg  contact sheets for a small author visual check

Usage (from the repository root):
    python mange/pipeline/03_run_experiments.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mange/data"
RESULTS = ROOT / "mange/results"
EMB = ROOT / "work/mange_embeddings"
SEED = 42
N_BOOT = 2000
MODELS = ["clip_vitb32", "bioclip_v1"]
SPEC_LEVELS = [0.90, 0.95, 0.99]
POS = "mange_reported"
NEG = "control_unlabelled"


# --------------------------------------------------------------------------- helpers
def load_mange_model(model: str):
    npz = np.load(EMB / f"{model}_images.npz", allow_pickle=True)
    text = json.loads((EMB / f"{model}_text.json").read_text())
    ids = list(npz["image_ids"])
    feats = npz["features"].astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    text_emb = {k: np.asarray(v["embeddings"], dtype=np.float32) for k, v in text.items()}
    prompts = {k: v["prompts"] for k, v in text.items()}
    return ids, feats, text_emb, prompts


def prompt_diff(feats: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    return (feats @ pos.T).mean(axis=1) - (feats @ neg.T).mean(axis=1)


def safe_auc(y_true, y_score) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def threshold_at_spec(neg_scores: np.ndarray, spec: float) -> float:
    return float(np.quantile(neg_scores, spec))


def group_index(values: np.ndarray) -> list[np.ndarray]:
    return [np.where(values == v)[0] for v in pd.unique(values)]


def cluster_bootstrap_auc(pos_scores, neg_scores, pos_groups, neg_groups, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    point = safe_auc(y, np.r_[pos_scores, neg_scores])
    vals = []
    for _ in range(n_boot):
        pg = rng.integers(0, len(pos_groups), len(pos_groups))
        ng = rng.integers(0, len(neg_groups), len(neg_groups))
        p = np.concatenate([pos_groups[i] for i in pg])
        q = np.concatenate([neg_groups[i] for i in ng])
        vals.append(safe_auc(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def cluster_bootstrap_sens(pos_scores, neg_scores, pos_groups, neg_groups, spec, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pg = rng.integers(0, len(pos_groups), len(pos_groups))
        ng = rng.integers(0, len(neg_groups), len(neg_groups))
        p = np.concatenate([pos_groups[i] for i in pg])
        q = np.concatenate([neg_groups[i] for i in ng])
        vals.append(float((p >= threshold_at_spec(q, spec)).mean()))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def make_lr(C=1.0, seed=SEED):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)


def eval_scores(pos_scores, neg_scores, pos_groups, neg_groups, extra_prefix="", extra_sets=None):
    pos_scores = np.asarray(pos_scores, dtype=float)
    neg_scores = np.asarray(neg_scores, dtype=float)
    # The bootstrap helpers take lists of score arrays (one per cluster), not index arrays.
    pos_groups = [pos_scores[g] for g in pos_groups]
    neg_groups = [neg_scores[g] for g in neg_groups]
    row = {}
    if len(pos_scores) and len(neg_scores):
        auc, lo, hi = cluster_bootstrap_auc(pos_scores, neg_scores, pos_groups, neg_groups)
        row.update({"auc": auc, "auc_ci_lo": lo, "auc_ci_hi": hi,
                    "average_precision": float(average_precision_score(
                        np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))],
                        np.r_[pos_scores, neg_scores]))})
        for spec in SPEC_LEVELS:
            thr = threshold_at_spec(neg_scores, spec)
            row[f"sens_at_spec{int(spec * 100)}"] = float((pos_scores >= thr).mean())
            slo, shi = cluster_bootstrap_sens(pos_scores, neg_scores, pos_groups, neg_groups, spec)
            row[f"sens_at_spec{int(spec * 100)}_ci_lo"] = slo
            row[f"sens_at_spec{int(spec * 100)}_ci_hi"] = shi
            row[f"threshold_spec{int(spec * 100)}"] = thr
    if extra_sets:
        for name, scores in extra_sets:
            scores = np.asarray(scores, dtype=float)
            for spec in SPEC_LEVELS:
                thr = threshold_at_spec(neg_scores, spec)
                row[f"{extra_prefix}{name}_flagged_at_spec{int(spec * 100)}"] = (
                    float((scores >= thr).mean()) if len(scores) else float("nan"))
                row[f"{extra_prefix}{name}_n"] = int(len(scores))
    row["n_pos"] = int(len(pos_scores))
    row["n_neg"] = int(len(neg_scores))
    return row


def load_old_embeddings(model: str):
    """Load yaws/leprosy panel embeddings from the original audit for a cross-disease check."""
    npz_path = ROOT / "data/embeddings" / f"{model}_images.npz"
    if not npz_path.exists():
        return None
    manifest = pd.read_csv(ROOT / "data/derived/manifest.csv")
    npz = np.load(npz_path, allow_pickle=True)
    ids = list(npz["image_ids"])
    feats = npz["features"].astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    positions = {img_id: i for i, img_id in enumerate(ids)}
    out = {}
    for dataset in ["yaws", "leprosy"]:
        sel = manifest.loc[manifest["dataset"] == dataset, "image_id"].tolist()
        idx = [positions[i] for i in sel if i in positions]
        out[dataset] = (feats[idx], sel)
    return out


def make_contact_sheet(rows: pd.DataFrame, out_path: Path, title: str, cols: int = 6, thumb: int = 190):
    rows = rows.reset_index(drop=True)
    if rows.empty:
        return
    n = len(rows)
    nrows = int(np.ceil(n / cols))
    pad, header = 26, 24
    W = cols * (thumb + pad) + pad
    H = header + nrows * (thumb + pad + 18) + pad
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 6), title, fill="black")
    for i, r in rows.iterrows():
        cx = pad + (i % cols) * (thumb + pad)
        cy = header + (i // cols) * (thumb + pad + 18)
        try:
            with Image.open(DATA / r["filename"]) as im:
                im = ImageOps.fit(im.convert("RGB"), (thumb, thumb), Image.LANCZOS)
                sheet.paste(im, (cx, cy))
        except Exception:
            draw.rectangle([cx, cy, cx + thumb, cy + thumb], outline="red")
        label = f"{r['image_id']} | {r.get('view_score', float('nan')):.2f}"
        draw.text((cx, cy + thumb + 2), label, fill="black")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "JPEG", quality=84, optimize=True)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DATA / "mange_metadata.csv")
    meta["is_pos"] = (meta["label"] == POS).astype(int)
    meta["group_observer"] = meta["observer"].fillna("").astype(str).str.strip()
    # Observers with blank login get their own group so no pseudo-pooling happens.
    blank = meta["group_observer"] == ""
    meta.loc[blank, "group_observer"] = "obs_" + meta.loc[blank, "observation_id"].astype(str)
    pos_idx = np.where(meta["is_pos"].to_numpy() == 1)[0]
    neg_idx = np.where(meta["is_pos"].to_numpy() == 0)[0]
    observers = meta["group_observer"].to_numpy()
    print(f"images={len(meta)} positives={len(pos_idx)} controls={len(neg_idx)} "
          f"observers={meta['group_observer'].nunique()}", flush=True)

    per_image = meta[["image_id", "filename", "observation_id", "label", "label_evidence", "species", "country",
                      "state", "observer", "observed_on", "quality_grade", "in_mange_project", "license",
                      "attribution", "photo_page", "observation_page", "description_excerpt"]].copy()
    per_image["view_score"] = np.nan
    summary: dict = {
        "counts": {
            "images": int(len(meta)), "positives": int(len(pos_idx)), "controls": int(len(neg_idx)),
            "observers": int(meta["group_observer"].nunique()),
            "positive_species": meta.loc[pos_idx, "species"].value_counts().to_dict(),
            "control_species": meta.loc[neg_idx, "species"].value_counts().to_dict(),
            "positive_country": meta.loc[pos_idx, "country"].value_counts().to_dict(),
            "control_country": meta.loc[neg_idx, "country"].value_counts().to_dict(),
            "positive_evidence": meta.loc[pos_idx, "label_evidence"].value_counts().to_dict(),
            "positive_quality": meta.loc[pos_idx, "quality_grade"].value_counts().to_dict(),
            "control_quality": meta.loc[neg_idx, "quality_grade"].value_counts().to_dict(),
            "positive_license": meta.loc[pos_idx, "license"].value_counts().to_dict(),
            "control_license": meta.loc[neg_idx, "license"].value_counts().to_dict(),
        },
        "models": {},
    }

    zero_rows, probe_rows, prompt_rows = [], [], []
    # Metadata-only baseline features (no pixels, no label-defining fields)
    meta_feats = meta[["species", "country", "quality_grade"]].copy()
    top_states = meta["state"].fillna("").value_counts().head(12).index.tolist()
    meta_feats["state_top"] = np.where(meta["state"].fillna("").isin(top_states), meta["state"].fillna(""), "other")
    dt = pd.to_datetime(meta["observed_on"], errors="coerce")
    meta_feats["month"] = dt.dt.month.fillna(0).astype(int)
    meta_feats["log_photos"] = np.log1p(meta["n_photos"].astype(float))
    meta_feats["has_coords"] = meta["latitude"].notna().astype(int)
    X_meta = pd.get_dummies(meta_feats, columns=["species", "country", "quality_grade", "state_top", "month"],
                            drop_first=False).astype(float)
    X_meta = (X_meta - X_meta.mean()) / (X_meta.std() + 1e-9)
    gkf = GroupKFold(n_splits=5)
    meta_oof = np.zeros(len(meta))
    for tr, te in gkf.split(X_meta, meta["is_pos"], groups=observers):
        clf = make_lr().fit(X_meta.iloc[tr], meta["is_pos"].to_numpy()[tr])
        meta_oof[te] = clf.decision_function(X_meta.iloc[te])
    baseline = {
        "protocol": "observer_grouped_cv_metadata_only",
        "features": list(X_meta.columns),
        "note": "species, country, top-12 state, quality grade, month, log photo count, coordinate presence",
    }
    g_pos = group_index(observers[pos_idx])
    g_neg = group_index(observers[neg_idx])
    baseline.update(eval_scores(meta_oof[pos_idx], meta_oof[neg_idx], g_pos, g_neg))
    baseline["auc_quality_grade_only"] = safe_auc(
        np.r_[np.ones(len(pos_idx)), np.zeros(len(neg_idx))],
        np.r_[(meta["quality_grade"].to_numpy()[pos_idx] == "research").astype(float),
              (meta["quality_grade"].to_numpy()[neg_idx] == "research").astype(float)])
    summary["metadata_only_baseline"] = baseline
    per_image["metadata_oof"] = meta_oof
    print(f"metadata-only baseline: AUC={baseline.get('auc', float('nan')):.3f}", flush=True)

    for model in MODELS:
        if not (EMB / f"{model}_images.npz").exists():
            print("missing embeddings for", model, "- skipped")
            continue
        print(f"\n=== {model} ===", flush=True)
        ids, feats, text, prompts = load_mange_model(model)
        assert ids == meta["image_id"].tolist(), "embedding order differs from metadata"
        F_pos, F_neg = feats[pos_idx], feats[neg_idx]

        # ---------------- zero-shot
        zs_ensemble = prompt_diff(feats, text["mange_ensemble"], text["control_ensemble"])
        zs_single = prompt_diff(feats, text["single_mange"], text["single_control"])
        style_close = (feats @ text["style_closeup_skin"].T).mean(axis=1)
        style_wide = (feats @ text["style_whole_animal_habitat"].T).mean(axis=1)
        per_image[f"{model}_zs_ensemble"] = zs_ensemble
        per_image[f"{model}_zs_single"] = zs_single
        per_image[f"{model}_style_closeup"] = style_close
        per_image[f"{model}_style_wide"] = style_wide
        for tag, scores in [("zs_ensemble", zs_ensemble), ("zs_single", zs_single)]:
            row = {"model": model, "score": tag}
            row.update(eval_scores(scores[pos_idx], scores[neg_idx], g_pos, g_neg))
            zero_rows.append(row)
            print(f"  {tag}: AUC={row['auc']:.3f} [{row['auc_ci_lo']:.3f},{row['auc_ci_hi']:.3f}] "
                  f"sens@95={row['sens_at_spec95']:.3f}", flush=True)
        for i in range(len(prompts["mange_ensemble"])):
            for j in range(len(prompts["control_ensemble"])):
                sc = prompt_diff(feats, text["mange_ensemble"][i:i + 1], text["control_ensemble"][j:j + 1])
                thr = threshold_at_spec(sc[neg_idx], 0.95)
                prompt_rows.append({
                    "model": model, "mange_prompt": prompts["mange_ensemble"][i],
                    "control_prompt": prompts["control_ensemble"][j],
                    "auc": safe_auc(meta["is_pos"].to_numpy(), sc),
                    "sens_at_spec95": float((sc[pos_idx] >= thr).mean()),
                })

        # ---------------- LR probe: observer-grouped CV
        oof = np.zeros(len(meta))
        fold_rows = []
        for fold, (tr, te) in enumerate(gkf.split(feats, meta["is_pos"], groups=observers), 1):
            clf = make_lr().fit(feats[tr], meta["is_pos"].to_numpy()[tr])
            oof[te] = clf.decision_function(feats[te])
            fold_rows.append({"model": model, "fold": fold, "n_train": int(len(tr)), "n_test": int(len(te)),
                              "test_pos": int(meta["is_pos"].to_numpy()[te].sum()),
                              "auc": safe_auc(meta["is_pos"].to_numpy()[te], oof[te])})
        row = {"model": model, "probe": "logreg_C1", "protocol": "observer_grouped_5fold_cv"}
        row.update(eval_scores(oof[pos_idx], oof[neg_idx], g_pos, g_neg))
        for f in fold_rows:
            row[f"fold{f['fold']}_auc"] = f["auc"]
        probe_rows.append(row)
        per_image[f"{model}_probe_oof"] = oof
        print(f"  probe observer-grouped CV: AUC={row['auc']:.3f} [{row['auc_ci_lo']:.3f},{row['auc_ci_hi']:.3f}] "
              f"sens@95={row['sens_at_spec95']:.3f}", flush=True)

        # Final full-data model (direction for tool + cross checks)
        clf_full = make_lr().fit(feats, meta["is_pos"].to_numpy())
        w, b = clf_full.coef_[0].astype(float), float(clf_full.intercept_[0])
        probe_full = feats @ w + b
        per_image[f"{model}_probe_full"] = probe_full
        operator = pd.DataFrame({"feature_index": np.arange(len(w)), "weight": w})
        # threshold calibrated on the out-of-fold controls
        tool_thresholds = {f"spec{int(s * 100)}": threshold_at_spec(oof[neg_idx], s) for s in SPEC_LEVELS}
        tool_thresholds["control_oof_q50"] = float(np.quantile(oof[neg_idx], 0.5))
        tool_thresholds["control_oof_q05"] = float(np.quantile(oof[neg_idx], 0.05))
        tool_thresholds["pos_oof_q50"] = float(np.quantile(oof[pos_idx], 0.5))
        tool_model = {
            "model": model, "display_name": "CLIP ViT-B/32" if model == "clip_vitb32" else "BioCLIP v1",
            "score_type": "logistic probe on L2-normalised CLIP image embedding",
            "weights": w.tolist(), "intercept": b,
            "thresholds": tool_thresholds,
            "outputs_of_interest": "sigmoid(score) shown only as a ranking aid; threshold at 95% control specificity is the flag rule",
        }
        (RESULTS / f"tool_model_{model}.json").write_text(json.dumps(tool_model))
        # drop feature_index table if not needed; keep weights in JSON only
        del operator

        # ---------------- geographic holdout
        for train_c, test_c in [("US", "CA"), ("CA", "US")]:
            tr = np.where((meta["country"].to_numpy() == train_c))[0]
            te = np.where((meta["country"].to_numpy() == test_c))[0]
            tr_pos, tr_neg = tr[meta["is_pos"].to_numpy()[tr] == 1], tr[meta["is_pos"].to_numpy()[tr] == 0]
            te_pos, te_neg = te[meta["is_pos"].to_numpy()[te] == 1], te[meta["is_pos"].to_numpy()[te] == 0]
            if len(tr_pos) < 10 or len(te_pos) < 5 or len(te_neg) < 5 or len(tr_neg) < 10:
                continue
            clf_geo = make_lr().fit(feats[tr], meta["is_pos"].to_numpy()[tr])
            sc = clf_geo.decision_function(feats)
            row = {"model": model, "probe": "logreg_C1",
                   "protocol": f"geography_holdout_train_{train_c}_test_{test_c}",
                   "n_train_pos": int(len(tr_pos)), "n_train_neg": int(len(tr_neg)),
                   "n_test_pos": int(len(te_pos)), "n_test_neg": int(len(te_neg))}
            row.update(eval_scores(sc[te_pos], sc[te_neg], group_index(observers[te_pos]),
                                   group_index(observers[te_neg])))
            probe_rows.append(row)
            print(f"  geo {train_c}->{test_c}: AUC={row['auc']:.3f} sens@95={row['sens_at_spec95']:.3f} "
                  f"(n_test={len(te_pos)}/{len(te_neg)})", flush=True)

        # ---------------- label-source holdout
        evidence = meta["label_evidence"].fillna("").astype(str).reset_index(drop=True)
        has_project = evidence.str.contains("project").to_numpy()
        proj_pos = pos_idx[has_project[pos_idx]]
        text_pos = pos_idx[~has_project[pos_idx]]
        for name, a_pos, b_pos in [("project_to_text", proj_pos, text_pos), ("text_to_project", text_pos, proj_pos)]:
            if len(a_pos) < 10 or len(b_pos) < 10:
                continue
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
            rel_tr, rel_te = next(splitter.split(neg_idx, groups=observers[neg_idx]))
            neg_train, neg_test = neg_idx[rel_tr], neg_idx[rel_te]
            tr = np.r_[a_pos, neg_train]
            clf_src = make_lr().fit(feats[tr], np.r_[np.ones(len(a_pos)), np.zeros(len(neg_train))])
            sc = clf_src.decision_function(feats)
            row = {"model": model, "probe": "logreg_C1", "protocol": f"label_source_holdout_{name}",
                   "n_train_pos": int(len(a_pos)), "n_train_neg": int(len(neg_train)),
                   "n_test_pos": int(len(b_pos)), "n_test_neg": int(len(neg_test))}
            row.update(eval_scores(sc[b_pos], sc[neg_test], group_index(observers[b_pos]),
                                   group_index(observers[neg_test])))
            probe_rows.append(row)
            print(f"  source {name}: AUC={row['auc']:.3f} sens@95={row['sens_at_spec95']:.3f} "
                  f"(n_test={len(b_pos)}/{len(neg_test)})", flush=True)

        # ---------------- research-grade positives only (observer-grouped CV)
        rg_pos = pos_idx[(meta["quality_grade"].to_numpy()[pos_idx] == "research")]
        sub = np.r_[rg_pos, neg_idx]
        rg_oof = np.zeros(len(meta))
        for tr, te in gkf.split(feats[sub], meta["is_pos"].to_numpy()[sub], groups=observers[sub]):
            clf_rg = make_lr().fit(feats[sub[tr]], meta["is_pos"].to_numpy()[sub[tr]])
            rg_oof[sub[te]] = clf_rg.decision_function(feats[sub[te]])
        row = {"model": model, "probe": "logreg_C1", "protocol": "research_grade_positives_only_cv",
               "n_pos": int(len(rg_pos)), "n_neg": int(len(neg_idx))}
        row.update(eval_scores(rg_oof[rg_pos], rg_oof[neg_idx], group_index(observers[rg_pos]), g_neg))
        probe_rows.append(row)
        print(f"  research-grade positives CV: AUC={row['auc']:.3f} sens@95={row['sens_at_spec95']:.3f}", flush=True)

        # ---------------- continuity: source/style prompt score vs probe on controls
        style_audit = {
            "spearman_probe_vs_closeup_on_controls": float(spearmanr(probe_full[neg_idx], style_close[neg_idx]).statistic),
            "spearman_probe_vs_wide_on_controls": float(spearmanr(probe_full[neg_idx], style_wide[neg_idx]).statistic),
            "auc_zs_closeup_minus_wide": safe_auc(meta["is_pos"].to_numpy(), style_close - style_wide),
        }

        # ---------------- cross-disease check on the original primate panels
        old = load_old_embeddings(model)
        extra_sets, cross = [], {}
        if old:
            thr95 = tool_thresholds["spec95"]
            for dataset in ["yaws", "leprosy"]:
                f_old, old_ids = old[dataset]
                if not len(f_old):
                    continue
                s_probe = f_old @ w + b
                s_zs = prompt_diff(f_old, text["mange_ensemble"], text["control_ensemble"])
                extra_sets.append((f"_{dataset}", s_probe))
                cross[dataset] = {
                    "n": int(len(f_old)),
                    "probe_flagged_at_control_spec95": float((s_probe >= thr95).mean()),
                    "probe_median": float(np.median(s_probe)),
                    "zs_mean": float(np.mean(s_zs)),
                    "probe_scores": [float(x) for x in s_probe],
                    "image_ids": old_ids,
                }
            if "yaws" in cross and "leprosy" in cross:
                cross["auc_yaws_vs_controls_probe"] = safe_auc(
                    np.r_[np.ones(len(old["yaws"][0])), np.zeros(len(neg_idx))],
                    np.r_[old["yaws"][0] @ w + b, probe_full[neg_idx]])
                cross["auc_leprosy_vs_controls_probe"] = safe_auc(
                    np.r_[np.ones(len(old["leprosy"][0])), np.zeros(len(neg_idx))],
                    np.r_[old["leprosy"][0] @ w + b, probe_full[neg_idx]])
        row_cross = {"model": model, "probe": "logreg_C1", "protocol": "cross_disease_primate_panels"}
        row_cross.update(eval_scores(oof[pos_idx], oof[neg_idx], g_pos, g_neg,
                                     extra_prefix="primate", extra_sets=extra_sets))
        probe_rows.append(row_cross)

        summary["models"][model] = {
            "zero_shot": [r for r in zero_rows if r["model"] == model],
            "probes": [r for r in probe_rows if r["model"] == model],
            "prompt_pair_auc_range": [float(min(r["auc"] for r in prompt_rows if r["model"] == model)),
                                      float(max(r["auc"] for r in prompt_rows if r["model"] == model))],
            "fold_aucs": fold_rows,
            "style_audit": style_audit,
            "cross_disease": cross,
            "tool_thresholds": tool_thresholds,
        }
        print(f"  cross-disease: yaws flagged={cross.get('yaws', {}).get('probe_flagged_at_control_spec95')} "
              f"leprosy flagged={cross.get('leprosy', {}).get('probe_flagged_at_control_spec95')}", flush=True)

    # ---------------- contact sheets for informal author visual check (CLIP probe full scores)
    score_col = "clip_vitb32_probe_full" if "clip_vitb32_probe_full" in per_image else "metadata_oof"
    review_dir = RESULTS / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    pos_ids = meta.index[meta["is_pos"] == 1].to_numpy()
    neg_ids = meta.index[meta["is_pos"] == 0].to_numpy()
    order = np.argsort(per_image[score_col].to_numpy())
    sheets = {
        "positives_random_24": (rng.choice(pos_ids, size=min(24, len(pos_ids)), replace=False), "Random reported-mange photos"),
        "positives_lowest_24": (pos_ids[np.argsort(per_image[score_col].to_numpy()[pos_ids])[:24]],
                                "Reported-mange photos with the LOWEST model scores"),
        "controls_highest_24": (neg_ids[np.argsort(-per_image[score_col].to_numpy()[neg_ids])[:24]],
                                "Control photos with the HIGHEST model scores"),
        "controls_random_24": (rng.choice(neg_ids, size=min(24, len(neg_ids)), replace=False), "Random control photos"),
    }
    for name, (sel, title) in sheets.items():
        sub = meta.loc[sel, ["image_id", "filename", "observation_id", "species", "observer", "license",
                             "photo_page", "observation_page", "description_excerpt"]].copy()
        sub["view_score"] = per_image[score_col].to_numpy()[sel]
        sub["sheet"] = name
        sub.to_csv(review_dir / f"{name}.csv", index=False)
        make_contact_sheet(sub, review_dir / f"{name}.jpg", title)

    # ---------------- save tables
    per_image.drop(columns=["filename"], errors="ignore").to_csv(RESULTS / "per_image_scores.csv", index=False)
    pd.DataFrame(zero_rows).to_csv(RESULTS / "metrics_zero_shot.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(RESULTS / "metrics_probes.csv", index=False)
    pd.DataFrame(prompt_rows).to_csv(RESULTS / "prompt_sensitivity.csv", index=False)
    summary["review_sheets"] = list(sheets)
    summary["counts"]["full_table_rows"] = int(len(meta))
    (RESULTS / "validation_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nSaved results to", RESULTS)


if __name__ == "__main__":
    main()
