#!/usr/bin/env python3
"""Run zero-shot, few-shot and style-control experiments on saved embeddings.

Inputs:
    data/derived/manifest.csv
    work/embeddings/<model>_images.npz, <model>_text.json

Outputs (results/):
    per_image_scores.csv        all scores for every image
    metrics_zero_shot.csv       AUC / sensitivity / confuser rates, with bootstrap CIs
    metrics_probes.csv          grouped CV probes, full-data (optimistic) probes
    metrics_style_controls.csv  source-style classifiers and leprosy-trained control
    prompt_sensitivity.csv      AUC for every yaws x healthy prompt pair
    loso_folds.csv              leave-one-source-out results
    field_top_flags.csv         highest-scoring field images
    summary.json                headline numbers used by the paper

Usage:
    python scripts/04_run_experiments.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prompts import HEALTHY_PROMPTS, SINGLE_HEALTHY, SINGLE_YAWS, SOURCE_PROMPTS, YAWS_PROMPTS  # noqa: E402

SEED = 42
N_BOOT = 2000
MODELS = ["clip_vitb32", "bioclip_v1"]
SPEC_LEVELS = [0.90, 0.95, 0.99]


# ----------------------------------------------------------------------------- helpers
def embedding_dir() -> Path:
    """Prefer freshly extracted embeddings in work/; fall back to the archived copies in data/."""
    for rel in ["work/embeddings", "data/embeddings"]:
        if (ROOT / rel / "clip_vitb32_images.npz").exists():
            return ROOT / rel
    raise FileNotFoundError("No embeddings found. Run scripts/03_extract_embeddings.py first.")


def load_model(model: str):
    emb_dir = embedding_dir()
    npz = np.load(emb_dir / f"{model}_images.npz", allow_pickle=True)
    text = json.loads((emb_dir / f"{model}_text.json").read_text())
    ids = list(npz["image_ids"])
    feats = npz["features"].astype(np.float32)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True)
    text_emb = {k: np.asarray(v["embeddings"], dtype=np.float32) for k, v in text.items()}
    return ids, feats, text_emb


def prompt_diff_scores(feats: np.ndarray, pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Mean similarity to positive prompts minus mean similarity to negative prompts."""
    return (feats @ pos.T).mean(axis=1) - (feats @ neg.T).mean(axis=1)


def safe_auc(y_true, y_score) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def threshold_at_spec(field_scores: np.ndarray, spec: float) -> float:
    """Threshold such that at least `spec` of field scores fall below it."""
    return float(np.quantile(field_scores, spec))


def metrics_at_threshold(yaws, field, leprosy, spec):
    thr = threshold_at_spec(field, spec)
    return {
        f"sens_at_spec{int(spec * 100)}": float((yaws >= thr).mean()),
        f"leprosy_flag_at_spec{int(spec * 100)}": float((leprosy >= thr).mean()),
    }


def cluster_bootstrap_auc(pos, neg, pos_groups, neg_groups, n_boot=N_BOOT, seed=SEED):
    """Cluster bootstrap CI for AUC. Groups are resampled with replacement."""
    rng = np.random.default_rng(seed)
    pos_groups = [np.asarray(g) for g in pos_groups]
    neg_groups = [np.asarray(g) for g in neg_groups]
    yaws = np.concatenate(pos_groups)
    field = np.concatenate(neg_groups)
    point = safe_auc(np.r_[np.ones(len(yaws)), np.zeros(len(field))], np.r_[yaws, field])
    vals = []
    for _ in range(n_boot):
        pg = rng.integers(0, len(pos_groups), len(pos_groups))
        ng = rng.integers(0, len(neg_groups), len(neg_groups))
        p = np.concatenate([pos_groups[i] for i in pg])
        q = np.concatenate([neg_groups[i] for i in ng])
        vals.append(safe_auc(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi)


def cluster_bootstrap_sens(pos, neg, pos_groups, neg_groups, spec, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    pos_groups = [np.asarray(g) for g in pos_groups]
    neg_groups = [np.asarray(g) for g in neg_groups]
    vals = []
    for _ in range(n_boot):
        pg = rng.integers(0, len(pos_groups), len(pos_groups))
        ng = rng.integers(0, len(neg_groups), len(neg_groups))
        p = np.concatenate([pos_groups[i] for i in pg])
        q = np.concatenate([neg_groups[i] for i in ng])
        thr = threshold_at_spec(q, spec)
        vals.append((p >= thr).mean())
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def make_lr(C=1.0, seed=SEED):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)


def group_index(values: np.ndarray):
    """Return list of index arrays, one per unique value, in stable order."""
    out = []
    for v in pd.unique(values):
        out.append(np.where(values == v)[0])
    return out


def main() -> None:
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT / "data/derived/manifest.csv")
    meta = manifest.set_index("image_id")

    yaws_idx = np.where(manifest["dataset"].to_numpy() == "yaws")[0]
    lep_idx = np.where(manifest["dataset"].to_numpy() == "leprosy")[0]
    field_idx_all = np.where(manifest["dataset"].to_numpy() == "field")[0]

    # Field split by observer: no observer appears in both parts.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
    ftr_rel, fte_rel = next(splitter.split(field_idx_all, groups=manifest["observer"].to_numpy()[field_idx_all]))
    field_train = field_idx_all[ftr_rel]
    field_test = field_idx_all[fte_rel]
    print(f"field train/test: {len(field_train)}/{len(field_test)}; "
          f"observers {manifest['observer'].iloc[field_train].nunique()}/{manifest['observer'].iloc[field_test].nunique()}")

    per_image = manifest[["image_id", "dataset", "label", "source_key", "group_id", "species", "country",
                          "site", "setting", "body_site", "observer", "latitude", "longitude"]].copy()
    per_image["field_split"] = "not_field"
    per_image.loc[field_train, "field_split"] = "train"
    per_image.loc[field_test, "field_split"] = "test"

    zero_rows, probe_rows, style_rows, prompt_rows, loso_rows, summary = [], [], [], [], [], {}
    summary["field_split"] = {"train": int(len(field_train)), "test": int(len(field_test)),
                              "train_observers": int(manifest["observer"].iloc[field_train].nunique()),
                              "test_observers": int(manifest["observer"].iloc[field_test].nunique())}
    summary["counts"] = {"yaws_panels": int(len(yaws_idx)), "leprosy_panels": int(len(lep_idx)),
                         "field": int(len(field_idx_all)),
                         "yaws_groups": int(manifest["group_id"].iloc[yaws_idx].nunique()),
                         "leprosy_groups": int(manifest["group_id"].iloc[lep_idx].nunique()),
                         "yaws_sources": sorted(manifest["source_key"].iloc[yaws_idx].unique().tolist())}

    for model in MODELS:
        print(f"\n=== {model} ===", flush=True)
        ids, feats, text = load_model(model)
        assert ids == manifest["image_id"].tolist(), "embedding order differs from manifest"
        F_test = feats[field_test]
        F_train = feats[field_train]
        Fy = feats[yaws_idx]
        Fl = feats[lep_idx]
        # ---------------- zero-shot scores
        zs_defs = {
            "yaws_ensemble": (text["yaws_ensemble"], text["healthy_ensemble"]),
            "healthy_ensemble": (text["healthy_ensemble"], text["yaws_ensemble"]),
            "single_pair": (text["single_yaws"], text["single_healthy"]),
        }
        yaws_text = text["yaws_ensemble"]
        healthy_text = text["healthy_ensemble"]
        single_y = text["single_yaws"]
        single_h = text["single_healthy"]
        per_image[f"{model}_zs_ensemble"] = prompt_diff_scores(feats, yaws_text, healthy_text)
        per_image[f"{model}_zs_single"] = prompt_diff_scores(feats, single_y, single_h)
        source_pos = text["source_clinical_or_paper"]
        source_neg = text["source_field_or_citizen_science"]
        per_image[f"{model}_zs_source"] = prompt_diff_scores(feats, source_pos, source_neg)

        yaws_groups_y = manifest["group_id"].to_numpy()[yaws_idx]
        field_groups_te = manifest["group_id"].to_numpy()[field_test]  # one photo per observation
        g_y = group_index(yaws_groups_y)
        g_f = group_index(field_groups_te)

        for score_name in ["zs_ensemble", "zs_single"]:
            scores = per_image[f"{model}_{score_name}"].to_numpy()
            s_y, s_f, s_l = scores[yaws_idx], scores[field_test], scores[lep_idx]
            auc, lo, hi = cluster_bootstrap_auc(s_y, s_f, [s_y[g] for g in g_y], [s_f[g] for g in g_f])
            row = {"model": model, "score": score_name, "auc": auc, "auc_ci_lo": lo, "auc_ci_hi": hi,
                   "average_precision": float(average_precision_score(np.r_[np.ones(len(s_y)), np.zeros(len(s_f))], np.r_[s_y, s_f])),
                   "n_pos": int(len(s_y)), "n_neg": int(len(s_f))}
            for spec in SPEC_LEVELS:
                row.update(metrics_at_threshold(s_y, s_f, s_l, spec))
                slo, shi = cluster_bootstrap_sens(s_y, s_f, [s_y[g] for g in g_y], [s_f[g] for g in g_f], spec)
                row[f"sens_at_spec{int(spec * 100)}_ci_lo"] = slo
                row[f"sens_at_spec{int(spec * 100)}_ci_hi"] = shi
            # individual-level mean score
            grp_mean = pd.Series(s_y, index=yaws_groups_y).groupby(level=0).mean().to_numpy()
            ind_auc = safe_auc(np.r_[np.ones(len(grp_mean)), np.zeros(len(s_f))], np.r_[grp_mean, s_f])
            row["auc_individual_mean"] = float(ind_auc)
            row["auc_source_prompt"] = float(safe_auc(np.r_[np.ones(len(s_y)), np.zeros(len(s_f))],
                                                       np.r_[per_image[f"{model}_zs_source"].to_numpy()[yaws_idx], per_image[f"{model}_zs_source"].to_numpy()[field_test]]))
            zero_rows.append(row)

            # prompt-pair sensitivity for the ensemble members (recorded once)
            if score_name == "zs_ensemble":
              for i in range(len(YAWS_PROMPTS)):
                for j in range(len(HEALTHY_PROMPTS)):
                    sc = prompt_diff_scores(feats, yaws_text[i:i + 1], healthy_text[j:j + 1])
                    prompt_rows.append({
                        "model": model, "yaws_prompt": YAWS_PROMPTS[i], "healthy_prompt": HEALTHY_PROMPTS[j],
                        "auc": safe_auc(np.r_[np.ones(len(yaws_idx)), np.zeros(len(field_test))],
                                        np.r_[sc[yaws_idx], sc[field_test]]),
                        "sens_at_spec95": float((sc[yaws_idx] >= threshold_at_spec(sc[field_test], 0.95)).mean()),
                        "leprosy_flag_at_spec95": float((sc[lep_idx] >= threshold_at_spec(sc[field_test], 0.95)).mean()),
                    })
            print(f"  {score_name}: AUC={auc:.3f} [{lo:.3f},{hi:.3f}] "
                  f"sens@95={row['sens_at_spec95']:.3f} lep@95={row['leprosy_flag_at_spec95']:.3f}", flush=True)

        # ---------------- probes
        def run_probe(name, train_idx, eval_idx, field_train_idx=field_train, C=1.0, kind="lr"):
            """Train on train_idx (positives) + field_train_idx (negatives); score eval_idx."""
            X = np.r_[feats[train_idx], feats[field_train_idx]]
            y = np.r_[np.ones(len(train_idx)), np.zeros(len(field_train_idx))]
            if kind == "lr":
                clf = make_lr(C=C).fit(X, y)
                w, b = clf.coef_[0], clf.intercept_[0]
            else:  # cosine prototype difference
                w = feats[train_idx].mean(axis=0) - feats[field_train_idx].mean(axis=0)
                b = 0.0
            return feats @ w + b, w

        def evaluate_probe(name, protocol, oof_yaws_scores, w, yaws_positions, field_te=field_test,
                           extra_flag_sets=None, note=""):
            """oof_yaws_scores is aligned with yaws_idx[yaws_positions]."""
            row = {"model": model, "probe": name, "protocol": protocol, "note": note}
            positions = np.asarray(yaws_positions)
            s_y = np.asarray(oof_yaws_scores, dtype=float)
            assert len(s_y) == len(positions)
            g_here = group_index(manifest["group_id"].to_numpy()[yaws_idx[positions]])
            s_f_all = feats[field_te] @ w
            auc, lo, hi = cluster_bootstrap_auc(s_y, s_f_all, [s_y[g] for g in g_here], [s_f_all[g] for g in g_f])
            row.update({"auc": auc, "auc_ci_lo": lo, "auc_ci_hi": hi,
                        "ap": float(average_precision_score(np.r_[np.ones(len(s_y)), np.zeros(len(s_f_all))], np.r_[s_y, s_f_all]))})
            for spec in SPEC_LEVELS:
                row.update(metrics_at_threshold(s_y, s_f_all, np.array([]), spec))
                slo, shi = cluster_bootstrap_sens(s_y, s_f_all, [s_y[g] for g in g_here], [s_f_all[g] for g in g_f], spec)
                row[f"sens_at_spec{int(spec * 100)}_ci_lo"] = slo
                row[f"sens_at_spec{int(spec * 100)}_ci_hi"] = shi
            if extra_flag_sets:
                for label, scores in extra_flag_sets:
                    for spec in SPEC_LEVELS:
                        thr = threshold_at_spec(s_f_all, spec)
                        row[f"{label}_flag_at_spec{int(spec * 100)}"] = float((scores >= thr).mean())
            grp_mean = pd.Series(s_y, index=manifest["group_id"].to_numpy()[yaws_idx[positions]]).groupby(level=0).mean().to_numpy()
            row["auc_individual_mean"] = float(safe_auc(np.r_[np.ones(len(grp_mean)), np.zeros(len(s_f_all))], np.r_[grp_mean, s_f_all]))
            # style-matched control: field test images in the top quartile of source score
            src = per_image[f"{model}_zs_source"].to_numpy()[field_te]
            hi_style = src >= np.quantile(src, 0.75)
            row["auc_top_style_quartile"] = float(safe_auc(np.r_[np.ones(len(s_y)), np.zeros(hi_style.sum())], np.r_[s_y, s_f_all[hi_style]]))
            row["field_top_flag_share_style_q4"] = float((s_f_all >= threshold_at_spec(s_f_all, 0.95)) [hi_style].mean() if hi_style.any() else np.nan)
            return row

        # group (individual) held-out CV for yaws probes
        for kind, pname in [("lr", "logreg_C1"), ("proto", "prototype_cosine")]:
            oof = np.zeros(len(yaws_idx))
            fold_rows = []
            for g in g_y:
                held = yaws_idx[g]
                train = np.setdiff1d(yaws_idx, held)
                sc, _ = run_probe(pname, train, held, kind=kind)
                oof[g] = sc[held]
            # final direction using all yaws panels (for confuser/field flags)
            _, w_full = run_probe(pname, yaws_idx, yaws_idx, kind=kind)
            row = evaluate_probe(pname, "leave_one_individual_out", oof, w_full, np.arange(len(yaws_idx)),
                                 extra_flag_sets=[("leprosy", feats[lep_idx] @ w_full)])
            src_dir = feats.T @ (feats @ (source_pos - source_neg).mean(axis=0))
            row["cosine_weight_with_source_prompt"] = float(
                np.dot(w_full / np.linalg.norm(w_full), src_dir / np.linalg.norm(src_dir)))
            probe_rows.append(row)
            per_image[f"{model}_{pname}_oof"] = np.nan
            per_image.loc[per_image.index[yaws_idx], f"{model}_{pname}_oof"] = oof
            per_image[f"{model}_{pname}_full"] = feats @ w_full
            print(f"  {pname} LOIO: AUC={row['auc']:.3f} [{row['auc_ci_lo']:.3f},{row['auc_ci_hi']:.3f}] "
                  f"sens@95={row['sens_at_spec95']:.3f} lep@95={row['leprosy_flag_at_spec95']:.3f}", flush=True)

            # in-sample positives (optimistic) probe for comparison
            clf_full = make_lr(1.0).fit(np.r_[feats[yaws_idx], feats[field_train]],
                                        np.r_[np.ones(len(yaws_idx)), np.zeros(len(field_train))])
            s_y_full = feats[yaws_idx] @ clf_full.coef_[0] + clf_full.intercept_[0]
            s_f_full = feats[field_test] @ clf_full.coef_[0] + clf_full.intercept_[0]
            s_l_full = feats[lep_idx] @ clf_full.coef_[0] + clf_full.intercept_[0]
            row_full = {"model": model, "probe": pname, "protocol": "in_sample_positives",
                        "auc": safe_auc(np.r_[np.ones(len(s_y_full)), np.zeros(len(s_f_full))], np.r_[s_y_full, s_f_full]),
                        "sens_at_spec95": float((s_y_full >= threshold_at_spec(s_f_full, 0.95)).mean()),
                        "leprosy_flag_at_spec95": float((s_l_full >= threshold_at_spec(s_f_full, 0.95)).mean())}
            probe_rows.append(row_full)

        # leave-one-source-out CV (sources with >=2 panels; Ramon main+supp merged)
        src_series = manifest["source_key"].replace({"ramon2026_main": "ramon2026", "ramon2026_supp": "ramon2026"})
        yaws_src = src_series.to_numpy()[yaws_idx]
        oof_loso = np.full(len(yaws_idx), np.nan)
        for src in pd.unique(yaws_src):
            held_mask = yaws_src == src
            if held_mask.sum() == len(yaws_idx):
                continue
            train = yaws_idx[~held_mask]
            held = yaws_idx[held_mask]
            clf = make_lr(1.0).fit(np.r_[feats[train], feats[field_train]],
                                   np.r_[np.ones(len(train)), np.zeros(len(field_train))])
            s_held = feats[held] @ clf.coef_[0] + clf.intercept_[0]
            oof_loso[held_mask] = s_held
            s_f = feats[field_test] @ clf.coef_[0] + clf.intercept_[0]
            thr = threshold_at_spec(s_f, 0.95)
            loso_rows.append({"model": model, "held_out_source": src, "n_train_pos": int(len(train)),
                              "n_held": int(len(held)), "auc": safe_auc(np.r_[np.ones(len(s_held)), np.zeros(len(s_f))], np.r_[s_held, s_f]),
                              "sens_at_spec95": float((s_held >= thr).mean())})
        valid = ~np.isnan(oof_loso)
        _, w_loso = run_probe("lr", yaws_idx, yaws_idx, kind="lr")
        row_loso = evaluate_probe("logreg_C1", "leave_one_source_out", oof_loso[valid], w_loso, np.where(valid)[0],
                                  extra_flag_sets=[("leprosy", feats[lep_idx] @ w_loso)],
                                  note="Ramon main+supp merged; pooled over 6 sources (all but one source are held out once)")
        row_loso["n_pos"] = int(valid.sum())
        probe_rows.append(row_loso)

        # ---------------- style controls
        # 1) publication-panel vs iNaturalist classifier (uses ALL panels, yaws + leprosy; no lesion labels)
        panel_idx = np.r_[yaws_idx, lep_idx]
        clf_style = make_lr(1.0).fit(np.r_[feats[panel_idx], feats[field_train]],
                                     np.r_[np.ones(len(panel_idx)), np.zeros(len(field_train))])
        s_style_field_te = feats[field_test] @ clf_style.coef_[0] + clf_style.intercept_[0]
        s_style_yaws = feats[yaws_idx] @ clf_style.coef_[0] + clf_style.intercept_[0]
        s_style_lep = feats[lep_idx] @ clf_style.coef_[0] + clf_style.intercept_[0]
        # 2) leprosy-trained control probe: never sees yaws panels
        lep_groups = group_index(manifest["group_id"].to_numpy()[lep_idx])
        oof_lep = np.zeros(len(lep_idx))
        for g in lep_groups:
            held = lep_idx[g]
            train = np.setdiff1d(lep_idx, held)
            clf = make_lr(1.0).fit(np.r_[feats[train], feats[field_train]],
                                   np.r_[np.ones(len(train)), np.zeros(len(field_train))])
            oof_lep[g] = feats[held] @ clf.coef_[0] + clf.intercept_[0]
        clf_lep = make_lr(1.0).fit(np.r_[feats[lep_idx], feats[field_train]],
                                   np.r_[np.ones(len(lep_idx)), np.zeros(len(field_train))])
        s_ctrl_field = feats[field_test] @ clf_lep.coef_[0] + clf_lep.intercept_[0]
        s_ctrl_yaws = feats[yaws_idx] @ clf_lep.coef_[0] + clf_lep.intercept_[0]
        thr_ctrl = threshold_at_spec(s_ctrl_field, 0.95)
        style = {
            "model": model,
            "style_classifier_auc_panels_vs_field": safe_auc(np.r_[np.ones(len(panel_idx)), np.zeros(len(field_test))],
                                                              np.r_[np.concatenate([s_style_yaws, s_style_lep]), s_style_field_te]),
            "style_classifier_yaws_flag_at_field_spec95": float((s_style_yaws >= threshold_at_spec(s_style_field_te, 0.95)).mean()),
            "style_classifier_leprosy_flag_at_field_spec95": float((s_style_lep >= threshold_at_spec(s_style_field_te, 0.95)).mean()),
            "leprosy_trained_control_auc_leprosy_oof_vs_field": safe_auc(
                np.r_[np.ones(len(oof_lep)), np.zeros(len(s_ctrl_field))], np.r_[oof_lep, s_ctrl_field]),
            "leprosy_trained_control_yaws_flag_at_field_spec95": float((s_ctrl_yaws >= thr_ctrl).mean()),
            "leprosy_trained_control_yaws_auc_vs_field": safe_auc(np.r_[np.ones(len(s_ctrl_yaws)), np.zeros(len(s_ctrl_field))],
                                                                   np.r_[s_ctrl_yaws, s_ctrl_field]),
            "spearman_probe_full_vs_source_prompt_field": float(spearmanr(
                per_image[f"{model}_logreg_C1_full"].to_numpy()[field_idx_all],
                per_image[f"{model}_zs_source"].to_numpy()[field_idx_all]).statistic),
        }
        style_rows.append(style)
        per_image[f"{model}_style_panel"] = feats @ clf_style.coef_[0] + clf_style.intercept_[0]
        per_image[f"{model}_leprosy_control"] = feats @ clf_lep.coef_[0] + clf_lep.intercept_[0]
        print(f"  style classifier AUC={style['style_classifier_auc_panels_vs_field']:.3f}; "
              f"leprosy-trained control flags {style['leprosy_trained_control_yaws_flag_at_field_spec95']:.3f} of yaws panels", flush=True)

        summary[model] = {
            "zero_shot": [r for r in zero_rows if r["model"] == model],
            "probes": [r for r in probe_rows if r["model"] == model],
            "style": style,
            "prompt_pair_auc_range": [float(min(r["auc"] for r in prompt_rows if r["model"] == model)),
                                      float(max(r["auc"] for r in prompt_rows if r["model"] == model))],
        }

    per_image.to_csv(results / "per_image_scores.csv", index=False)
    pd.DataFrame(zero_rows).to_csv(results / "metrics_zero_shot.csv", index=False)
    pd.DataFrame(probe_rows).to_csv(results / "metrics_probes.csv", index=False)
    pd.DataFrame(style_rows).to_csv(results / "metrics_style_controls.csv", index=False)
    pd.DataFrame(prompt_rows).to_csv(results / "prompt_sensitivity.csv", index=False)
    pd.DataFrame(loso_rows).to_csv(results / "loso_folds.csv", index=False)

    # top-flagged field images (95% threshold of their own field split, using OOF-style full probe and zero-shot)
    top_tables = []
    for model in MODELS:
        sc = per_image[f"{model}_logreg_C1_full"].to_numpy()
        f_test_scores = sc[field_test]
        thr = threshold_at_spec(f_test_scores, 0.95)
        sel = field_idx_all[sc[field_idx_all] >= thr]
        tab = per_image.loc[sel, ["image_id", "species", "country", "observer", "group_id"]].copy()
        tab["model"] = model
        tab["probe_score"] = sc[sel]
        tab["zs_score"] = per_image[f"{model}_zs_ensemble"].to_numpy()[sel]
        tab["zs_source"] = per_image[f"{model}_zs_source"].to_numpy()[sel]
        top_tables.append(tab.sort_values("probe_score", ascending=False).head(25))
    pd.concat(top_tables, ignore_index=True).to_csv(results / "field_top_flags.csv", index=False)

    summary["yaws_panel_scores"] = per_image.loc[per_image["dataset"] == "yaws",
        ["image_id", "group_id", "source_key", "species", "country"] + [c for c in per_image.columns if "_zs_" in c or "_logreg" in c or "_prototype" in c or "_leprosy_control" in c or "_style" in c]
    ].to_dict(orient="records")
    (results / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nSaved results to", results)


if __name__ == "__main__":
    main()
