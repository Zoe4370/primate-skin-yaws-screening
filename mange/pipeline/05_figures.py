#!/usr/bin/env python3
"""Figures and summary tables for the mange screening study.

Inputs:  mange/data/mange_metadata.csv, mange/results/per_image_scores.csv,
         mange/results/metrics_*.csv, mange/results/validation_summary.json
Outputs: mange/figures/fig*.png, mange/results/within_state.csv,
         mange/results/tables.md
Usage (from the repository root):
    python mange/pipeline/05_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "mange/data"
RES = ROOT / "mange/results"
FIG = ROOT / "mange/figures"
FIG.mkdir(parents=True, exist_ok=True)

COL = {"clip_vitb32": "#b2182b", "bioclip_v1": "#2166ac", "baseline": "#6b7280", "pos": "#b2182b", "neg": "#4b5563"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def main() -> None:
    meta = pd.read_csv(DATA / "mange_metadata.csv")
    scores = pd.read_csv(RES / "per_image_scores.csv")
    summary = json.loads((RES / "validation_summary.json").read_text())
    keep = [c for c in scores.columns if c == "image_id" or c == "metadata_oof" or c.endswith(
        ("_probe_oof", "_probe_full", "_zs_ensemble", "_zs_single", "_style_closeup", "_style_wide"))]
    df = meta.merge(scores[keep], on="image_id", how="left")
    pos = df["label"] == "mange_reported"
    fig_no = 0

    # ---------------- fig 1: dataset at a glance
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ax = axes[0, 0]
    order = ["Canis latrans", "Vulpes vulpes", "Urocyon cinereoargenteus"]
    names = ["Coyote", "Red fox", "Gray fox"]
    p_counts = [int((pos & (df.species == s)).sum()) for s in order]
    n_counts = [int(((~pos) & (df.species == s)).sum()) for s in order]
    x = np.arange(len(order))
    ax.bar(x - 0.18, p_counts, 0.36, color=COL["pos"], label="Reported mange")
    ax.bar(x + 0.18, n_counts, 0.36, color=COL["neg"], label="Control")
    for i, (a, b) in enumerate(zip(p_counts, n_counts)):
        ax.text(i - 0.18, a + 8, str(a), ha="center", fontsize=8)
        ax.text(i + 0.18, b + 8, str(b), ha="center", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylabel("Photos")
    ax.set_title("A. Species (matched 1:1)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    ev = df.loc[pos, "label_evidence"].value_counts()
    labels = ["project + text", "project only", "text only"]
    vals = [int(ev.get("project+text", 0)), int(ev.get("project", 0)), int(ev.get("text", 0))]
    ax.barh(labels, vals, color=["#d97706", "#b2182b", "#e5a3a7"])
    for i, v in enumerate(vals):
        ax.text(v + 8, i, str(v), va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("Reported-mange photos")
    ax.set_title("B. How the positive label was set")

    ax = axes[1, 0]
    lic_order = ["cc-by-nc", "cc-by", "cc0", "cc-by-sa", "cc-by-nc-sa"]
    p_lic = [int((pos & (df.license == l)).sum()) for l in lic_order]
    n_lic = [int(((~pos) & (df.license == l)).sum()) for l in lic_order]
    x = np.arange(len(lic_order))
    ax.bar(x - 0.18, p_lic, 0.36, color=COL["pos"], label="Reported mange")
    ax.bar(x + 0.18, n_lic, 0.36, color=COL["neg"], label="Control")
    ax.set_xticks(x, lic_order, rotation=20, ha="right")
    ax.set_ylabel("Photos")
    ax.set_title("C. Photo licences (all reusable, attribution kept)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    years = pd.to_datetime(df["observed_on"], errors="coerce").dt.year
    bins = np.arange(2000, 2028, 2)
    ax.hist(years[pos], bins=bins, color=COL["pos"], alpha=0.7, label="Reported mange")
    ax.hist(years[~pos], bins=bins, color=COL["neg"], alpha=0.55, label="Control")
    ax.set_xlabel("Observation year")
    ax.set_ylabel("Photos")
    ax.set_title("D. Observation years")
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Sarcoptic-mange screening set from iNaturalist (1,906 photos; 1,435 observers)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig1_dataset.png")
    plt.close(fig)

    # ---------------- fig 2: score distributions
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, model, title in [(axes[0], "clip_vitb32", "CLIP ViT-B/32"), (axes[1], "bioclip_v1", "BioCLIP v1")]:
        col = f"{model}_probe_oof"
        s_pos = df.loc[pos, col].to_numpy()
        s_neg = df.loc[~pos, col].to_numpy()
        thr = summary["models"][model]["tool_thresholds"]["spec95"]
        bins = np.linspace(min(s_pos.min(), s_neg.min()), max(s_pos.max(), s_neg.max()), 46)
        ax.hist(s_neg, bins=bins, density=True, alpha=0.55, color=COL["neg"], label="Control (unlabelled)")
        ax.hist(s_pos, bins=bins, density=True, alpha=0.55, color=COL["pos"], label="Reported mange")
        ax.axvline(thr, color="black", lw=1.4, ls="--", label=f"95% control cut-off ({thr:.2f})")
        probe_row = pd.read_csv(RES / "metrics_probes.csv")
        row = probe_row[(probe_row["model"] == model) & (probe_row["protocol"] == "observer_grouped_5fold_cv")].iloc[0]
        ax.set_title(f"{title}\nOOF AUC={row['auc']:.3f}; sens@95%={row['sens_at_spec95']:.3f}")
        ax.set_xlabel("Logistic probe score (out-of-fold)")
        ax.set_ylabel("Density")
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_scores.png")
    plt.close(fig)

    # ---------------- fig 3: ROC curves
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    y = pos.astype(int).to_numpy()
    def add_roc(scores, label, color, ls="-", lw=1.8):
        fpr, tpr, _ = roc_curve(y, scores)
        auc = roc_auc_score(y, scores)
        ax.plot(fpr, tpr, label=f"{label} (AUC {auc:.3f})", color=color, ls=ls, lw=lw)
    add_roc(df["clip_vitb32_probe_oof"], "CLIP probe, observer-grouped CV", COL["clip_vitb32"])
    add_roc(df["bioclip_v1_probe_oof"], "BioCLIP v1 probe, observer-grouped CV", COL["bioclip_v1"])
    add_roc(df["clip_vitb32_zs_ensemble"], "CLIP zero-shot ensemble", COL["clip_vitb32"], ls=":", lw=1.5)
    add_roc(df["bioclip_v1_zs_ensemble"], "BioCLIP v1 zero-shot ensemble", COL["bioclip_v1"], ls=":", lw=1.5)
    add_roc(df["metadata_oof"], "Metadata only (no pixels)", COL["baseline"], ls="--", lw=1.4)
    ax.plot([0, 1], [0, 1], color="#d1d5db", lw=0.8)
    ax.set_xlabel("False-positive rate (controls flagged)")
    ax.set_ylabel("True-positive rate (reported-mange flagged)")
    ax.set_title("ROC: sarcoptic-mange screening from public photos")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_roc.png")
    plt.close(fig)

    # ---------------- fig 4: validation protocols
    protocols = [
        ("observer_grouped_5fold_cv", "Observer-grouped CV"),
        ("geography_holdout_train_US_test_CA", "Train US → test Canada"),
        ("geography_holdout_train_CA_test_US", "Train Canada → US"),
        ("label_source_holdout_project_to_text", "Train project → text-only"),
        ("label_source_holdout_text_to_project", "Train text-only → project"),
        ("research_grade_positives_only_cv", "Research-grade positives only"),
    ]
    probe_df = pd.read_csv(RES / "metrics_probes.csv")
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(protocols) + 2)
    width = 0.36
    for k, (model, name) in enumerate([("clip_vitb32", "CLIP ViT-B/32"), ("bioclip_v1", "BioCLIP v1")]):
        vals = []
        for key, _ in protocols:
            row = probe_df[(probe_df["model"] == model) & (probe_df["protocol"] == key)]
            vals.append(float(row["auc"].iloc[0]) if len(row) else np.nan)
        zrow = pd.read_csv(RES / "metrics_zero_shot.csv")
        zs = zrow[(zrow["model"] == model) & (zrow["score"] == "zs_ensemble")]
        vals.append(float(zs["auc"].iloc[0]))
        vals.append(float(summary["metadata_only_baseline"]["auc"]))
        ax.bar(x + (k - 0.5) * width, vals, width, color=COL[model], label=name)
        for xi, v in zip(x + (k - 0.5) * width, vals):
            if not np.isnan(v):
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
    labels = [p[1] for p in protocols] + ["Zero-shot ensemble", "Metadata only"]
    ax.set_xticks(x, labels, rotation=22, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("AUC")
    ax.set_title("How the score transfers: AUC by validation protocol")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_validation.png")
    plt.close(fig)

    # ---------------- within-state analysis + cross-disease
    within_rows = []
    for model in ["clip_vitb32", "bioclip_v1"]:
        col = f"{model}_probe_oof"
        for state, g in df.groupby(df["state"].fillna("").str.upper()):
            npos = int((g["label"] == "mange_reported").sum())
            nneg = int((g["label"] == "control_unlabelled").sum())
            if npos >= 15 and nneg >= 15:
                auc = float(roc_auc_score((g["label"] == "mange_reported").astype(int), g[col]))
                within_rows.append({"model": model, "state": state if state else "(blank/other)",
                                    "n_pos": npos, "n_neg": nneg, "auc": auc})
    within = pd.DataFrame(within_rows)
    within.to_csv(RES / "within_state.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax = axes[0]
    states = within["state"].unique()
    x = np.arange(len(states))
    for k, model in enumerate(["clip_vitb32", "bioclip_v1"]):
        sub = within[within["model"] == model].set_index("state").reindex(states)
        ax.bar(x + (k - 0.5) * 0.36, sub["auc"], 0.36, color=COL[model],
               label="CLIP" if model == "clip_vitb32" else "BioCLIP v1")
        for xi, v in zip(x + (k - 0.5) * 0.36, sub["auc"]):
            if pd.notna(v):
                ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax.axhline(0.5, color="#9ca3af", lw=0.8, ls=":")
    ax.set_xticks(x, states, rotation=25, ha="right")
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("AUC")
    ax.set_title("Within-state AUC (≥15 photos per class)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    ax = axes[1]
    cross = summary["models"]
    metrics = [("cross_yaws", "Yaws-like panels (n=26)"), ("cross_leprosy", "Leprosy-like panels (n=7)")]
    x = np.arange(2)
    for k, (model, name) in enumerate([("clip_vitb32", "CLIP"), ("bioclip_v1", "BioCLIP v1")]):
        vals = [cross[model]["cross_disease"]["yaws"]["probe_flagged_at_control_spec95"],
                cross[model]["cross_disease"]["leprosy"]["probe_flagged_at_control_spec95"]]
        ax.bar(x + (k - 0.5) * 0.36, vals, 0.36, color=COL[model], label=name)
        for xi, v in zip(x + (k - 0.5) * 0.36, vals):
            ax.text(xi, v + 0.015, f"{v*100:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x, [m[1] for m in metrics])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share flagged at 95% control cut-off")
    ax.set_title("Cross-disease flags: mange probe on primate panels")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_transfer_and_confounders.png")
    plt.close(fig)

    # ---------------- tables.md
    lines = ["# Mange study tables", "",
             "## Dataset", "",
             f"- Photos: {len(df)} ({int(pos.sum())} reported-mange, {int((~pos).sum())} controls), {df['observer'].nunique()} observer logins.",
             "- Species x country counts are matched 1:1 between classes by construction (seed 42).",
             "- Positive label evidence: " + ", ".join(f"{k} {v}" for k, v in df.loc[pos, 'label_evidence'].value_counts().items()) + ".",
             "", "## Validation summary (probe = logistic regression on CLIP/BioCLIP image embeddings)", ""]
    for model, name in [("clip_vitb32", "CLIP ViT-B/32"), ("bioclip_v1", "BioCLIP v1")]:
        lines += [f"### {name}", "", "| Protocol | AUC | Sens@95% | n pos / neg |", "|:---|---:|---:|:---|"]
        mm = summary["models"][model]
        for r in mm["probes"]:
            if r["protocol"].startswith("cross_disease"):
                continue
            lines.append(f"| {r['protocol']} | {r.get('auc', float('nan')):.3f} | {r.get('sens_at_spec95', float('nan')):.3f} | {r.get('n_pos', '')} / {r.get('n_neg', '')} |")
        z = mm["zero_shot"][0]
        lines.append(f"| zero-shot ensemble | {z['auc']:.3f} | {z['sens_at_spec95']:.3f} | {z['n_pos']} / {z['n_neg']} |")
        b = summary["metadata_only_baseline"]
        lines.append(f"| metadata only (both models) | {b['auc']:.3f} | {b['sens_at_spec95']:.3f} | {b['n_pos']} / {b['n_neg']} |")
        cd = mm["cross_disease"]
        lines += ["", f"Primate panels flagged at the 95% control cut-off: yaws-like {cd['yaws']['probe_flagged_at_control_spec95']*100:.1f}% "
                      f"({cd['yaws']['n']}), leprosy-like {cd['leprosy']['probe_flagged_at_control_spec95']*100:.1f}% ({cd['leprosy']['n']}). "
                      f"AUC yaws vs controls {cd['auc_yaws_vs_controls_probe']:.3f}; leprosy vs controls {cd['auc_leprosy_vs_controls_probe']:.3f}.", ""]
    lines += ["## Within-state AUC (out-of-fold probe scores; states with >=15 photos per class)", "",
              within.round(3).to_markdown(index=False), ""]
    (RES / "tables.md").write_text("\n".join(lines))
    print("wrote", FIG, "and", RES / "tables.md")


if __name__ == "__main__":
    main()
