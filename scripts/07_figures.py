#!/usr/bin/env python3
"""Generate all paper figures from results/ and data/.

Outputs: results/figures/fig*.png|jpg
Usage: python scripts/07_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prompts import HEALTHY_PROMPTS, YAWS_PROMPTS  # noqa: E402

FIG = ROOT / "results/figures"
FIG.mkdir(parents=True, exist_ok=True)

C_YAWS = "#b2182b"
C_LEP = "#e08214"
C_FIELD = "#5b8db8"
C_MODEL = {"clip_vitb32": "#1f5a8a", "bioclip_v1": "#2a9d8f"}
MODEL_LABEL = {"clip_vitb32": "CLIP ViT-B/32", "bioclip_v1": "BioCLIP v1 (ViT-B/16)"}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 180, "savefig.dpi": 180, "font.family": "DejaVu Sans",
})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def short_prompt(p):
    return {
        "a photo of a primate with a yaws-like skin lesion": "yaws-like lesion",
        "a photo of a monkey or ape with an ulcer or open skin sore": "ulcer / open sore",
        "a close-up photo of a skin lesion on a primate": "close-up lesion",
        "a wildlife photograph of a primate with a cutaneous lesion": "cutaneous lesion",
        "a photo of an animal with a skin disease": "animal skin disease",
        "a photo of a primate with an infected skin wound": "infected wound",
        "a photo of a healthy primate with clear skin": "healthy, clear skin",
        "a wildlife photograph of a monkey or ape without skin lesions": "without lesions",
        "a photo of a primate with normal, unbroken skin": "normal, unbroken skin",
        "a photo of a wild primate in its natural habitat": "wild in habitat",
        "a photo of a healthy animal": "healthy animal",
        "a photo of a primate with intact fur and skin": "intact fur and skin",
    }[p]


# ---------------------------------------------------------------- fig 1 feasibility
def fig_feasibility(manifest):
    les = manifest[manifest["dataset"].isin(["yaws", "leprosy"])].copy()
    yaws = les[les["dataset"] == "yaws"]
    renamed = {"mubemba2020": "Mubemba 2020", "goldberg2025": "Goldberg 2025", "chuma2018": "Chuma 2018",
               "knauf2015": "Knauf 2015", "labarrere2026": "Labarrere 2026",
               "ramon2026_main": "Ramon 2026", "ramon2026_supp": "Ramon 2026"}
    y2 = yaws.assign(src=yaws["source_key"].map(renamed))
    order = y2.groupby("src").size().sort_values().index.tolist()
    panels = y2.groupby("src").size().reindex(order)
    indiv = y2.groupby("src")["group_id"].nunique().reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    colors = [C_YAWS if s != "Ramon 2026" else "#d6604d" for s in order]
    bars = ax.barh(order, panels.values, color=colors, height=0.65)
    for b, p, i in zip(bars, panels.values, indiv.values):
        ax.text(p + 0.25, b.get_y() + b.get_height() / 2, f"{p} panel{'s' if p > 1 else ''} / {i} indiv.", va="center", fontsize=8)
    ax.axvline(50, color="black", ls="--", lw=1)
    ax.text(49.4, len(order) - 0.45, "pre-set target: 50–100 images", fontsize=7.5, ha="right", va="top")
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.set_xlabel("yaws-like panels")
    ax.set_title("A. Yaws-like panels found in open sources (n = 26; 18 individuals)")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    lp = les[les["dataset"] == "leprosy"]
    counts = [len(yaws), yaws["group_id"].nunique(), yaws["source_key"].replace(
        {"ramon2026_main": "Ramon 2026", "ramon2026_supp": "Ramon 2026"}).nunique(), len(lp), lp["group_id"].nunique()]
    labels = ["Yaws-like\npanels", "Yaws-like\nindividuals", "Yaws-like\npapers", "Leprosy\npanels", "Leprosy\nindividuals"]
    cols = [C_YAWS, C_YAWS, "#d6604d", C_LEP, C_LEP]
    bars = ax.bar(labels, counts, color=cols, width=0.62)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.4, str(c), ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 32)
    ax.set_ylabel("count")
    ax.set_title("B. Feasibility outcome: below the 50–100 target")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig1_feasibility.png")


# ---------------------------------------------------------------- fig 2 field composition
def fig_field(field, acq):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.15, 0.8]})
    cc = field["country"].value_counts().sort_values()
    axes[0].barh(cc.index, cc.values, color=C_FIELD, height=0.65)
    for y, v in enumerate(cc.values):
        axes[0].text(v + 4, y, str(v), va="center", fontsize=7.5)
    axes[0].set_xlim(0, cc.max() * 1.16)
    axes[0].set_title("A. Field images by country (11)")
    axes[0].set_xlabel("images")
    axes[0].grid(axis="x", alpha=0.25)

    sp = field["species"].value_counts().sort_values()
    axes[1].barh(sp.index, sp.values, color="#7fa8c9", height=0.65)
    for y, v in enumerate(sp.values):
        axes[1].text(v + 4, y, str(v), va="center", fontsize=7.5)
    axes[1].set_xlim(0, sp.max() * 1.16)
    axes[1].set_title(f"B. Field images by species ({len(sp)})")
    axes[1].set_xlabel("images")
    axes[1].grid(axis="x", alpha=0.25)

    lic = field["license"].value_counts()
    axes[2].barh(lic.index, lic.values, color=["#9ecae1", "#6baed6", "#3182bd", "#08519c", "#deebf7"][:len(lic)], height=0.6)
    for y, v in enumerate(lic.values):
        axes[2].text(v + 12, y, str(v), va="center", fontsize=7.5)
    axes[2].set_xlim(0, lic.max() * 1.22)
    axes[2].set_title("C. Photo licences (all allow reuse)")
    axes[2].set_xlabel("images")
    axes[2].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig2_field_composition.png")


# ---------------------------------------------------------------- fig 3 score distributions
def fig_score_distributions(scores, manifest):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8))
    rng = np.random.default_rng(0)
    for row, model in enumerate(["clip_vitb32", "bioclip_v1"]):
        for col, (colname, title) in enumerate([
            (f"{model}_zs_ensemble", "Zero-shot, prompt ensemble minus field"),
            (f"{model}_logreg_C1_oof", "Few-shot probe, held-out individual (OOF)"),
        ]):
            ax = axes[row, col]
            s = scores.copy()
            ft = s[(s["dataset"] == "field") & (s["field_split"] == "test")]
            if col == 0:
                yv = s.loc[s["dataset"] == "yaws", f"{model}_zs_ensemble"].to_numpy()
                lv = s.loc[s["dataset"] == "leprosy", f"{model}_zs_ensemble"].to_numpy()
                fv = ft[f"{model}_zs_ensemble"].to_numpy()
                zs_name = "zero-shot score"
            else:
                yv = s.loc[s["dataset"] == "yaws", f"{model}_logreg_C1_oof"].to_numpy()
                lv = s.loc[s["dataset"] == "leprosy", f"{model}_logreg_C1_full"].to_numpy()
                fv = ft[f"{model}_logreg_C1_full"].to_numpy()
                zs_name = "probe logit"
            # For the probe panel the field/threshold come from the full probe, yaws from OOF folds.
            data = [yv, lv, fv]
            bp = ax.boxplot(data, vert=False, widths=0.5, showfliers=False, patch_artist=True,
                            medianprops=dict(color="black", lw=1.2), whis=(5, 95))
            for patch, c in zip(bp["boxes"], [C_YAWS, C_LEP, C_FIELD]):
                patch.set_facecolor(c)
                patch.set_alpha(0.35)
                patch.set_edgecolor(c)
            for i, (vals, c) in enumerate(zip(data, [C_YAWS, C_LEP, C_FIELD]), start=1):
                if len(vals) <= 40:
                    ax.scatter(vals, i + rng.uniform(-0.16, 0.16, len(vals)), s=16, color=c, alpha=0.85, zorder=3, edgecolor="white", linewidth=0.3)
                else:
                    ax.scatter(vals, i + rng.uniform(-0.25, 0.25, len(vals)), s=4, color=c, alpha=0.18, zorder=3)
            ax.set_yticks([1, 2, 3])
            ax.set_yticklabels([f"Yaws-like panels (n={len(yv)})", f"Leprosy panels (n={len(lv)})", f"Field test (n={len(fv)})"])
            ax.set_title(f"{MODEL_LABEL[model]}\n{title}", fontsize=9.5)
            ax.set_xlabel(zs_name)
            ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig3_score_distributions.png")


# ---------------------------------------------------------------- fig 4 ROC
def fig_roc(scores, zs, probes):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    ft = scores[(scores["dataset"] == "field") & (scores["field_split"] == "test")]
    for ax, model in zip(axes, ["clip_vitb32", "bioclip_v1"]):
        y = scores[scores["dataset"] == "yaws"]
        curves = [
            ("Zero-shot ensemble", y[f"{model}_zs_ensemble"].to_numpy(), ft[f"{model}_zs_ensemble"].to_numpy(), C_MODEL[model], "-"),
            ("Zero-shot single pair", y[f"{model}_zs_single"].to_numpy(), ft[f"{model}_zs_single"].to_numpy(), C_MODEL[model], ":"),
            ("Probe, held-out individual (OOF)", y[f"{model}_logreg_C1_oof"].to_numpy(), ft[f"{model}_logreg_C1_full"].to_numpy(), C_YAWS, "-"),
            ("Prototype cosine, held-out indiv.", y[f"{model}_prototype_cosine_oof"].to_numpy(), ft[f"{model}_prototype_cosine_full"].to_numpy(), C_LEP, "-"),
            ("Leprosy-trained control (never saw yaws)", y[f"{model}_leprosy_control"].to_numpy(), ft[f"{model}_leprosy_control"].to_numpy(), "#6a3d9a", "--"),
            ("Panel-vs-field style classifier", y[f"{model}_style_panel"].to_numpy(), ft[f"{model}_style_panel"].to_numpy(), "#777777", "-."),
        ]
        for label, yv, fv, c, ls in curves:
            yy = np.r_[np.ones(len(yv)), np.zeros(len(fv))]
            ss = np.r_[yv, fv]
            fpr, tpr, _ = roc_curve(yy, ss)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(yy, ss)
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.8, label=f"{label} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--", alpha=0.5)
        ax.set_xlabel("1 − specificity on field images (proxy)")
        ax.set_ylabel("sensitivity on yaws-like panels")
        ax.set_title(f"{MODEL_LABEL[model]}: yaws-like panels vs {len(ft)} field images")
        ax.legend(fontsize=6.6, loc="lower right", frameon=True)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save(fig, "fig4_roc.png")


# ---------------------------------------------------------------- fig 5 summary bars
def fig_summary_bars(zs, probes):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    specs = [
        ("auc", "auc_ci_lo", "auc_ci_hi", "A. ROC-AUC (yaws-like vs field test)"),
        ("sens_at_spec95", "sens_at_spec95_ci_lo", "sens_at_spec95_ci_hi", "B. Sensitivity at 95% field specificity"),
        ("leprosy_flag_at_spec95", None, None, "C. Leprosy panels flagged at 95% field specificity"),
    ]
    items = []
    for model in ["clip_vitb32", "bioclip_v1"]:
        z_ens = zs[(zs["model"] == model) & (zs["score"] == "zs_ensemble")].iloc[0]
        z_single = zs[(zs["model"] == model) & (zs["score"] == "zs_single")].iloc[0]
        p = probes[(probes["model"] == model) & (probes["probe"] == "logreg_C1")]
        p_loio = p[p["protocol"] == "leave_one_individual_out"].iloc[0]
        p_ins = p[p["protocol"] == "in_sample_positives"].iloc[0]
        p_loso = p[p["protocol"] == "leave_one_source_out"].iloc[0]
        proto = probes[(probes["model"] == model) & (probes["probe"] == "prototype_cosine") &
                       (probes["protocol"] == "leave_one_individual_out")].iloc[0]
        items.extend([
            (model, "Zero-shot ensemble", z_ens),
            (model, "Zero-shot single", z_single),
            (model, "Probe (held-out indiv.)", p_loio),
            (model, "Prototype (held-out indiv.)", proto),
            (model, "Probe (held-out source)", p_loso),
            (model, "Probe (in-sample pos.)", p_ins),
        ])
    names = [f"{MODEL_LABEL[m].split(' (')[0]}\n{lab}" for m, lab, _ in items]
    x = np.arange(len(items))
    for ax, (key, lo_k, hi_k, title) in zip(axes, specs):
        vals = np.array([float(r.get(key, np.nan)) for _, _, r in items])
        colors = [C_MODEL[m] if lab.startswith("Zero") else (C_YAWS if lab.startswith("Probe") else C_LEP) for m, lab, _ in items]
        bars = ax.bar(x, vals, color=colors, width=0.72, alpha=0.9)
        hi = vals.copy()
        ok = ~np.isnan(vals)
        if lo_k:
            lo = np.array([float(r.get(lo_k, np.nan)) for _, _, r in items])
            hi = np.array([float(r.get(hi_k, np.nan)) for _, _, r in items])
            ok = ~np.isnan(lo)
            ax.errorbar(x[ok], vals[ok], yerr=[vals[ok] - lo[ok], hi[ok] - vals[ok]], fmt="none", ecolor="black", capsize=2.5, lw=1)
        tops = vals.copy()
        tops[ok] = hi[ok] if lo_k else tops[ok]
        for xi, v, top in zip(x, vals, tops):
            if not np.isnan(v):
                ax.text(xi, top + 0.02, f"{v:.2f}", ha="center", fontsize=6.6, rotation=90, va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=90, fontsize=6.5)
        ax.set_ylim(0, 1.3)
        ax.set_title(title, fontsize=9.2)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("value")
    handles = [Patch(color=C_MODEL["clip_vitb32"], label="CLIP: zero-shot"), Patch(color=C_MODEL["bioclip_v1"], label="BioCLIP: zero-shot"),
               Patch(color=C_YAWS, label="Probe"), Patch(color=C_LEP, label="Prototype")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    save(fig, "fig5_metrics_summary.png")


# ---------------------------------------------------------------- fig 6 confounding
def fig_confounding(scores, style, probes, zs):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    # (a) flag rates of confuser/closed-set probes
    ax = axes[0, 0]
    labels, vals, cols = [], [], []
    for model in ["clip_vitb32", "bioclip_v1"]:
        st = style[style["model"] == model].iloc[0]
        p = probes[(probes["model"] == model) & (probes["probe"] == "logreg_C1") &
                   (probes["protocol"] == "leave_one_individual_out")].iloc[0]
        m = MODEL_LABEL[model].split(" (")[0]
        labels += [f"{m}: yaws probe\n→ leprosy", f"{m}: leprosy-trained\ncontrol → yaws", f"{m}: panel-style\nclassifier → yaws"]
        vals += [p["leprosy_flag_at_spec95"], st["leprosy_trained_control_yaws_flag_at_field_spec95"],
                 st["style_classifier_yaws_flag_at_field_spec95"]]
        cols += [C_LEP, "#6a3d9a", "#777777"]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=6.6, rotation=18, ha="right")
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("flag rate at 95% field specificity")
    ax.set_title("A. Confuser panels flagged as 'lesion-positive'", fontsize=9.2)
    ax.grid(axis="y", alpha=0.25)

    # (b) scatter: source-prompt score vs probe score on field images (CLIP)
    ax = axes[0, 1]
    f = scores[scores["dataset"] == "field"]
    for model, marker in [("clip_vitb32", "o"), ("bioclip_v1", "^")]:
        rho = f[[f"{model}_zs_source", f"{model}_logreg_C1_full"]].corr(method="spearman").iloc[0, 1]
        ax.scatter(f[f"{model}_zs_source"], f[f"{model}_logreg_C1_full"], s=5, alpha=0.25,
                   color=C_MODEL[model], marker=marker, label=f"{MODEL_LABEL[model].split(' (')[0]} (Spearman ρ = {rho:.2f})")
    ax.set_xlabel("zero-shot source-prompt score (paper/clinical minus field)")
    ax.set_ylabel("yaws-probe score (full model)")
    ax.set_title("B. Field images: source style tracks probe score", fontsize=9.2)
    ax.legend(fontsize=7, frameon=True)
    ax.grid(alpha=0.2)

    # (c) style-matched AUC and AUC drop
    ax = axes[1, 0]
    groups = ["CLIP: yaws probe", "CLIP: prototype", "BioCLIP: yaws probe", "BioCLIP: prototype"]
    all_auc, q4_auc = [], []
    for model in ["clip_vitb32", "bioclip_v1"]:
        for probe in ["logreg_C1", "prototype_cosine"]:
            r = probes[(probes["model"] == model) & (probes["probe"] == probe) &
                       (probes["protocol"] == "leave_one_individual_out")].iloc[0]
            all_auc.append(r["auc"]); q4_auc.append(r["auc_top_style_quartile"])
    xx = np.arange(len(groups))
    ax.bar(xx - 0.18, all_auc, width=0.36, color="#4d4d4d", label="all field-test images")
    ax.bar(xx + 0.18, q4_auc, width=0.36, color="#bdbdbd", label="field images in top style quartile")
    for i, (a, b) in enumerate(zip(all_auc, q4_auc)):
        ax.text(i - 0.18, a + 0.015, f"{a:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.015, f"{b:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xx); ax.set_xticklabels(groups, fontsize=7.2)
    ax.set_ylim(0, 1.12); ax.set_ylabel("ROC-AUC (held-out individual)")
    ax.set_title("C. Style-matched control images do not remove separation", fontsize=9.2)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # (d) zero-shot prompt pair range vs chosen ensemble
    ax = axes[1, 1]
    p = pd.read_csv(ROOT / "results/prompt_sensitivity.csv")
    for i, model in enumerate(["clip_vitb32", "bioclip_v1"]):
        v = p[p["model"] == model]["auc"].to_numpy()
        ax.scatter(np.full(len(v), i) + np.random.default_rng(1).uniform(-0.12, 0.12, len(v)), v, s=14,
                   color=C_MODEL[model], alpha=0.6)
        ens = zs[(zs["model"] == model) & (zs["score"] == "zs_ensemble")].iloc[0]
        single = zs[(zs["model"] == model) & (zs["score"] == "zs_single")].iloc[0]
        ax.scatter([i], [ens["auc"]], marker="*", s=160, color="black", zorder=5, label="ensemble (reported)" if i == 0 else None)
        ax.scatter([i], [single["auc"]], marker="D", s=40, color="white", edgecolor="black", zorder=5, label="single pair (reported)" if i == 0 else None)
        ax.text(i + 0.16, np.median(v), f"median\n{np.median(v):.2f}", fontsize=7, va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["CLIP ViT-B/32", "BioCLIP v1"])
    ax.set_ylabel("ROC-AUC, yaws-like vs field test")
    ax.set_title("D. All 36 pre-specified yaws × healthy prompt pairs", fontsize=9.2)
    ax.set_ylim(0.35, 1.02)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig6_confounding.png")


# ---------------------------------------------------------------- fig 7 prompt heatmaps
def fig_prompt_heatmaps():
    p = pd.read_csv(ROOT / "results/prompt_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9))
    for ax, model in zip(axes, ["clip_vitb32", "bioclip_v1"]):
        d = p[p["model"] == model].copy()
        d["yp"] = d["yaws_prompt"].map(short_prompt)
        d["hp"] = d["healthy_prompt"].map(short_prompt)
        yp_order = [short_prompt(x) for x in YAWS_PROMPTS]
        hp_order = [short_prompt(x) for x in HEALTHY_PROMPTS]
        mat = d.pivot(index="yp", columns="hp", values="auc").reindex(index=yp_order, columns=hp_order).to_numpy()
        im = ax.imshow(mat, cmap="RdYlBu_r", vmin=0.45, vmax=1.0, aspect="auto")
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.6,
                        color="white" if (mat[i, j] > 0.86 or mat[i, j] < 0.52) else "black")
        ax.set_xticks(range(len(hp_order))); ax.set_xticklabels(hp_order, rotation=35, ha="right", fontsize=7.2)
        ax.set_yticks(range(len(yp_order))); ax.set_yticklabels(yp_order, fontsize=7.2)
        ax.set_xlabel("healthy / negative prompt")
        ax.set_ylabel("yaws / positive prompt")
        ax.set_title(f"{MODEL_LABEL[model]}: AUC per prompt pair\n(mean {mat.mean():.2f}, range {mat.min():.2f}–{mat.max():.2f})", fontsize=9.2)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="ROC-AUC")
    fig.tight_layout()
    save(fig, "fig7_prompt_heatmaps.png")


# ---------------------------------------------------------------- fig 8 map
def fig_map():
    sites = pd.read_csv(ROOT / "data/external/known_sites.csv")
    fns = pd.read_csv(ROOT / "results/field_nearest_site.csv")
    field = pd.read_csv(ROOT / "data/field/field_metadata.csv")
    grid = pd.read_csv(ROOT / "results/spatial_grid.csv")
    geo = json.loads((ROOT / "data/external/ne_110m_admin_0_countries.geojson").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.0))
    site_rows = []
    for ax, mode in zip(axes, ["raw", "obs"]):
        for feat in geo["features"]:
            geom = feat["geometry"]
            polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
            for poly in polys:
                ring = np.asarray(poly[0])
                ax.plot(ring[:, 0], ring[:, 1], color="#b0b0b0", lw=0.35, zorder=1)
                ax.fill(ring[:, 0], ring[:, 1], color="#f4f4f2", zorder=0)
        ax.set_xlim(-18, 42); ax.set_ylim(-12, 17)
        if mode == "raw":
            ax.scatter(field["longitude"], field["latitude"], s=7, color=C_FIELD, alpha=0.45, zorder=2,
                       label=f"iNaturalist field images (n={len(field)})")
            ax.set_title("A. Field images and published sites (raw locations)")
        else:
            ax.scatter(grid["longitude"], grid["latitude"], s=10 + 70 * grid["observer_weight"] / grid["observer_weight"].max(),
                       color=C_FIELD, alpha=0.6, zorder=2, edgecolor="white", linewidth=0.4)
            ax.set_title("B. Observer-normalised image density on a 1° grid")
            for _, r in sites.iterrows():
                ax.add_patch(plt.Circle((r["longitude"], r["latitude"]), 0.45, color=C_YAWS, alpha=0.10, zorder=1))
        for _, r in sites.iterrows():
            ax.scatter(r["longitude"], r["latitude"], marker="^", s=55, color=C_YAWS, edgecolor="black", linewidth=0.4, zorder=4)
        for num, (_, r) in enumerate(sites.iterrows(), start=1):
            ax.text(r["longitude"] + 0.45, r["latitude"] + 0.35, str(num), fontsize=6.6, fontweight="bold",
                    color="#4a0d0d", zorder=6)
        if mode == "raw":
            site_rows = [f"{i}. {r['site'].replace(' Community Nature Reserve', ' CNR').replace(' National Park', ' NP')}"
                         for i, (_, r) in enumerate(sites.iterrows(), start=1)]
        ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.15)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=C_FIELD, markersize=6, label="iNaturalist field image (raw)"),
               Line2D([0], [0], marker="^", color="w", markerfacecolor=C_YAWS, markeredgecolor="black", markersize=8, label="published yaws/leprosy panel site (numbered 1–9)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=C_FIELD, markeredgecolor="white", markersize=10, alpha=0.6, label="observer-normalised grid weight")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.4, frameon=False, bbox_to_anchor=(0.5, 0.055))
    fig.text(0.5, 0.005, "   ".join(site_rows[:5]) + "\n" + "   ".join(site_rows[5:]), ha="center", va="bottom", fontsize=6.8, color="#4a0d0d")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, "fig8_map.png")


def fig_spatial():
    fns = pd.read_csv(ROOT / "results/field_nearest_site.csv")
    sp = json.loads((ROOT / "results/spatial_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    d = fns["nearest_site_km"].to_numpy()
    ax = axes[0]
    ax.hist(np.clip(d, 0, 800), bins=40, color=C_FIELD, alpha=0.85)
    for k, (band, c) in enumerate([(25, C_YAWS), (50, C_LEP), (100, "#666666")]):
        ax.axvline(band, color=c, ls="--", lw=1.1)
        share = (d <= band).mean() * 100
        ax.text(band + 8, ax.get_ylim()[1] * (0.97 - 0.14 * k), f"≤{band} km: {share:.1f}%", fontsize=7.2, color=c, va="top")
    ax.set_xlabel("distance to nearest published panel site (km; clipped at 800)")
    ax.set_ylabel("field images")
    ax.set_title("A. Most field images are far from published sites", fontsize=9.5)
    ax.grid(alpha=0.2)

    ax = axes[1]
    perm = sp.get("proximity_permutation", {})
    labels, within, beyond = [], [], []
    for model in ["clip_vitb32", "bioclip_v1"]:
        for tag, tname in [("zero_shot", "zero-shot"), ("probe", "probe")]:
            k = f"{model}_{tag}"
            if k in perm:
                labels.append(f"{MODEL_LABEL[model].split(' (')[0]}\n{tname}")
                within.append(perm[k]["flag_rate_within_50km"] * 100)
                beyond.append(perm[k]["flag_rate_beyond_50km"] * 100)
    x = np.arange(len(labels))
    ax.bar(x - 0.18, within, width=0.36, color="#c6dbef", edgecolor="#3182bd", label="field images within 50 km of a published site")
    ax.bar(x + 0.18, beyond, width=0.36, color="#fdd0a2", edgecolor="#d94801", label="field images beyond 50 km")
    for i, (a, b) in enumerate(zip(within, beyond)):
        ax.text(i - 0.18, a + 0.2, f"{a:.1f}%", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.2, f"{b:.1f}%", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("flag rate at within-split 95th percentile")
    ax.set_title("B. Top-5% flags are not concentrated near published sites", fontsize=9.5)
    ax.legend(fontsize=6.8, loc="upper right")
    ax.set_ylim(0, max(within + beyond) * 1.55 + 0.5)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save(fig, "fig9_spatial_coverage.png")


# ---------------------------------------------------------------- fig 10 heatmap montage
def fig_heatmap_montage():
    ids = ["YL_004", "YL_005", "YL_009", "YL_014", "YL_025", "LP_004"]
    from PIL import Image
    ims = [Image.open(FIG / f"heatmap_{i}.jpg").convert("RGB") for i in ids]
    w = max(im.width for im in ims)
    scale = [w / im.width for im in ims]
    ims = [im.resize((w, round(im.height * s)), Image.LANCZOS) for im, s in zip(ims, scale)]
    cols, rows = 2, 3
    row_h = [max(ims[r * cols + c].height for c in range(cols)) for r in range(rows)]
    canvas = Image.new("RGB", (w * cols, sum(row_h)), "white")
    y = 0
    for r in range(rows):
        for c in range(cols):
            canvas.paste(ims[r * cols + c], (c * w, y))
        y += row_h[r]
    canvas.save(FIG / "fig10_heatmap_montage.jpg", quality=88)
    print("wrote fig10_heatmap_montage.jpg", canvas.size)


def main():
    manifest = pd.read_csv(ROOT / "data/derived/manifest.csv")
    field = pd.read_csv(ROOT / "data/field/field_metadata.csv")
    scores = pd.read_csv(ROOT / "results/per_image_scores.csv")
    zs = pd.read_csv(ROOT / "results/metrics_zero_shot.csv")
    probes = pd.read_csv(ROOT / "results/metrics_probes.csv")
    style = pd.read_csv(ROOT / "results/metrics_style_controls.csv")
    acq = json.loads((ROOT / "data/field/acquisition_summary.json").read_text())

    fig_feasibility(manifest)
    fig_field(field, acq)
    fig_score_distributions(scores, manifest)
    fig_roc(scores, zs, probes)
    fig_summary_bars(zs, probes)
    fig_confounding(scores, style, probes, zs)
    fig_prompt_heatmaps()
    fig_map()
    fig_spatial()
    fig_heatmap_montage()


if __name__ == "__main__":
    main()
