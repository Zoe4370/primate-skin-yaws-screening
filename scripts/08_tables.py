#!/usr/bin/env python3
"""Build paper-ready markdown tables and descriptive statistics from results/.

Outputs:
    results/tables.md
    results/descriptive_stats.json
Usage: python scripts/08_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_LABEL = {"clip_vitb32": "CLIP ViT-B/32", "bioclip_v1": "BioCLIP v1 (ViT-B/16)"}


def fmt(v, nd=3):
    if pd.isna(v):
        return "—"
    if isinstance(v, str):
        return v
    return f"{v:.{nd}f}"


def main() -> None:
    res = ROOT / "results"
    manifest = pd.read_csv(ROOT / "data/derived/manifest.csv")
    lesions = pd.read_csv(ROOT / "data/lesions/lesion_metadata.csv")
    field = pd.read_csv(ROOT / "data/field/field_metadata.csv")
    zs = pd.read_csv(res / "metrics_zero_shot.csv")
    probes = pd.read_csv(res / "metrics_probes.csv")
    style = pd.read_csv(res / "metrics_style_controls.csv")
    spatial = json.loads((res / "spatial_summary.json").read_text())
    per_image = pd.read_csv(res / "per_image_scores.csv")
    tables = []

    # ---- Table 1: lesion panels by source
    les = lesions.copy()
    src_label = {
        "mubemba2020": "Mubemba et al. 2020, Emerg. Infect. Dis. 26(6):1283–1286",
        "goldberg2025": "Goldberg et al. 2025, Emerg. Infect. Dis. 31(4):799–803",
        "chuma2018": "Chuma et al. 2018, Emerg. Infect. Dis. 24(6):1002–1009",
        "knauf2015": "Knauf et al. 2015, PLOS ONE 10(11):e0143100",
        "labarrere2026": "Labarrere et al. 2026, iScience (PMC13571651)",
        "ramon2026_main": "Ramon et al. 2026, EcoHealth, Fig. 3a–g",
        "ramon2026_supp": "Ramon et al. 2026, EcoHealth, Suppl. Fig. 1a–f",
        "hockings2021": "Hockings et al. 2021, Nature 598:652–656, Fig. 1a–g",
    }
    rows = []
    for src, g in les.groupby("source_key", sort=False):
        rows.append({
            "Source": src_label.get(src, src),
            "Label": "yaws-like" if g["label"].iloc[0] == "yaws_like" else "leprosy-like",
            "Species (panels)": "; ".join(f"*{k}* ({v})" for k, v in g["species"].value_counts().items()),
            "Site(s)": "; ".join(sorted(g["site"].unique())),
            "Setting": "; ".join(sorted(g["setting"].unique())),
            "Panels": len(g),
            "Individuals": g["group_id"].nunique(),
            "Licence": "; ".join(sorted(g["license"].unique())),
        })
    t1 = pd.DataFrame(rows)
    md = ["## Table 1. Published lesion panels in the benchmark\n",
          t1.to_markdown(index=False)]
    tables.append("\n".join(md))

    # ---- Table 2: zero-shot
    rows = []
    for _, r in zs.iterrows():
        rows.append({
            "Model": MODEL_LABEL[r["model"]],
            "Score": {"zs_ensemble": "Prompt ensemble (6 vs 6)", "zs_single": "Single prompt pair"}[r["score"]],
            "ROC-AUC [95% CI]": f"{r['auc']:.3f} [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}]",
            "AP": fmt(r["average_precision"]),
            "Sens @90% spec": fmt(r["sens_at_spec90"]),
            "Sens @95% spec": fmt(r["sens_at_spec95"]),
            "Sens @99% spec": fmt(r["sens_at_spec99"]),
            "Leprosy flagged @95%": fmt(r["leprosy_flag_at_spec95"]),
            "Source-prompt AUC": fmt(r["auc_source_prompt"]),
        })
    tables.append("## Table 2. Zero-shot results (26 yaws-like panels vs 746 held-out field images)\n\n" +
                  pd.DataFrame(rows).to_markdown(index=False))

    # ---- Table 3: probes
    rows = []
    for _, r in probes.iterrows():
        if pd.isna(r["auc"]):
            continue
        rows.append({
            "Model": MODEL_LABEL[r["model"]],
            "Probe": {"logreg_C1": "Logistic regression (C=1)", "prototype_cosine": "Prototype cosine"}.get(r["probe"], r["probe"]),
            "Protocol": {"leave_one_individual_out": "Leave-one-individual-out",
                         "leave_one_source_out": "Leave-one-source-out",
                         "in_sample_positives": "In-sample positives (optimistic)"}.get(r["protocol"], r["protocol"]),
            "ROC-AUC [95% CI]": (f"{r['auc']:.3f} [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}]"
                                 if pd.notna(r["auc_ci_lo"]) else f"{r['auc']:.3f}"),
            "Sens @95% spec": fmt(r["sens_at_spec95"]),
            "Leprosy flagged @95%": fmt(r["leprosy_flag_at_spec95"]),
            "AUC, top style quartile": fmt(r["auc_top_style_quartile"]),
        })
    tables.append("## Table 3. Few-shot probes and controls (yaws-like panels vs 746 field-test images)\n\n" +
                  pd.DataFrame(rows).to_markdown(index=False))

    # ---- Table 4: style controls
    rows = []
    for _, r in style.iterrows():
        rows.append({
            "Model": MODEL_LABEL[r["model"]],
            "Style classifier AUC (all 33 panels vs field)": fmt(r["style_classifier_auc_panels_vs_field"]),
            "Style classifier flags yaws @95%": fmt(r["style_classifier_yaws_flag_at_field_spec95"]),
            "Leprosy-trained control AUC on yaws vs field": fmt(r["leprosy_trained_control_yaws_auc_vs_field"]),
            "Leprosy-trained control flags yaws @95%": fmt(r["leprosy_trained_control_yaws_flag_at_field_spec95"]),
            "Spearman ρ (probe vs source prompt), field": fmt(r["spearman_probe_full_vs_source_prompt_field"]),
        })
    tables.append("## Table 4. Source-style controls and cross-disease confuser test\n\n" +
                  pd.DataFrame(rows).to_markdown(index=False))

    # ---- Table 5: spatial coverage
    rows = [{ "Nearest-site band": f"≤ {band} km",
              "Field images": (f"{spatial[f'field_within_{band}km']} ({spatial[f'field_share_within_{band}km']*100:.1f}%)"
                               if f"field_within_{band}km" in spatial else "—"),
              "Of which local-precision coordinates": spatial.get(f"local_coord_within_{band}km", "—")}
            for band in [25, 50, 100]]
    rows.append({"Nearest-site band": "All field images", "Field images": f"{spatial['n_field']} (100%)",
                 "Of which local-precision coordinates": spatial["precision_mix"].get("local", "—")})
    rows.append({"Nearest-site band": "Country/region-level coordinates", "Field images": f"{spatial['precision_mix'].get('country_or_region', 0)}",
                 "Of which local-precision coordinates": "—"})
    tables.append("## Table 5. Spatial coverage of the 1,500 iNaturalist field images (9 published panel sites)\n\n" +
                  pd.DataFrame(rows).to_markdown(index=False))

    (res / "tables.md").write_text("\n\n".join(tables) + "\n")

    # ---- descriptive stats for the paper
    yaws = manifest[manifest["dataset"] == "yaws"]
    lep = manifest[manifest["dataset"] == "leprosy"]
    field_obs_years = field["observed_on"].astype(str).str.slice(0, 4).replace("", None).dropna()
    stats = {
        "field": {
            "images": int(len(field)),
            "observations": int(field["observation_id"].nunique()),
            "species": int(field["species"].nunique()),
            "countries": int(field["country"].nunique()),
            "observers": int(field["observer"].nunique()),
            "licenses": field["license"].value_counts().to_dict(),
            "observed_on_min": str(field["observed_on"].min()),
            "observed_on_max": str(field["observed_on"].max()),
            "species_counts": field["species"].value_counts().to_dict(),
            "country_counts": field["country"].value_counts().to_dict(),
            "observers_with_single_image": int((field["observer"].value_counts() == 1).sum()),
            "top_observers": field["observer"].value_counts().head(5).to_dict(),
            "precision": spatial["precision_mix"],
        },
        "lesions": {
            "yaws_panels": int(len(yaws)),
            "yaws_individuals": int(yaws["group_id"].nunique()),
            "yaws_papers": int(yaws["source_key"].replace({"ramon2026_main": "ramon2026", "ramon2026_supp": "ramon2026"}).nunique()),
            "yaws_species": yaws["species"].value_counts().to_dict(),
            "yaws_n_species": int(yaws["species"].nunique()),
            "yaws_countries": yaws["country"].value_counts().to_dict(),
            "yaws_settings": yaws["setting"].value_counts().to_dict(),
            "yaws_body_sites": yaws["body_site"].value_counts().to_dict(),
            "leprosy_panels": int(len(lep)),
            "leprosy_individuals": int(lep["group_id"].nunique()),
            "leprosy_species": lep["species"].value_counts().to_dict(),
            "leprosy_countries": lep["country"].value_counts().to_dict(),
            "leprosy_settings": lep["setting"].value_counts().to_dict(),
            "license_counts": lesions["license"].value_counts().to_dict(),
        },
        "spatial": {k: v for k, v in spatial.items() if k not in ("sites", "panel_sites")},
    }
    (res / "descriptive_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print((res / "tables.md").read_text()[:1500])
    print(json.dumps(stats["field"], indent=1, default=str)[:900])
    print(json.dumps(stats["lesions"], indent=1, default=str)[:1400])


if __name__ == "__main__":
    main()
