#!/usr/bin/env python3
"""Spatial coverage audit: where iNaturalist field images sit relative to published sites.

Inputs:
    data/field/field_metadata.csv
    data/lesions/lesion_metadata.csv
    results/per_image_scores.csv (optional; uses whatever columns exist)
Outputs:
    data/external/known_sites.csv
    results/field_nearest_site.csv
    results/spatial_grid.csv
    results/spatial_summary.json
Usage:
    python scripts/06_spatial.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SITE_BANDS_KM = [25, 50, 100]

# Approximate centroids of the sites reported by the included published panels.
# Coordinates are rounded and intended for coarse coverage checks only.
SITES = [
    ("Sangaredi", "Guinea", 10.63, -13.47, "YL_001", "Mubemba et al. 2020"),
    ("Haut Niger National Park", "Guinea", 10.35, -10.65, "YL_002,YL_003", "Mubemba et al. 2020"),
    ("Cantanhez National Park", "Guinea-Bissau", 11.25, -15.05, "YL_014-YL_026,LP_001-LP_003", "Ramon et al. 2026; Hockings et al. 2021"),
    ("Tai National Park", "Cote d'Ivoire", 5.85, -7.35, "LP_004-LP_007", "Hockings et al. 2021"),
    ("Dindefelo Community Nature Reserve", "Senegal", 12.35, -12.30, "YL_011-YL_013", "Labarrere et al. 2026"),
    ("Niokolo-Koba National Park", "Senegal", 13.07, -12.72, "YL_010", "Knauf et al. 2015"),
    ("Kibale National Park", "Uganda", 0.50, 30.40, "YL_004-YL_007", "Goldberg et al. 2025"),
    ("Lake Manyara National Park", "Tanzania", -3.60, 35.80, "YL_008", "Chuma et al. 2018"),
    ("Tarangire National Park", "Tanzania", -3.85, 36.00, "YL_009", "Chuma et al. 2018"),
]


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main() -> None:
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/external").mkdir(parents=True, exist_ok=True)
    sites = pd.DataFrame(SITES, columns=["site", "country", "latitude", "longitude", "panels", "reference"])
    sites.to_csv(ROOT / "data/external/known_sites.csv", index=False)

    field = pd.read_csv(ROOT / "data/field/field_metadata.csv")
    lesions = pd.read_csv(ROOT / "data/lesions/lesion_metadata.csv")
    site_lat, site_lon, site_name = sites["latitude"].to_numpy(), sites["longitude"].to_numpy(), sites["site"].to_numpy()

    flat, flon = field["latitude"].to_numpy(), field["longitude"].to_numpy()
    dist = haversine_km(flat[:, None], flon[:, None], site_lat[None, :], site_lon[None, :])
    nearest = dist.argmin(axis=1)
    field["nearest_site"] = site_name[nearest]
    field["nearest_site_km"] = dist.min(axis=1)
    # A coarse coordinate (place_guess equal to the country name) is treated as country-level only.
    field["coord_precision"] = np.where(field["place_guess"].astype(str).str.strip() == field["country"].astype(str).str.strip(),
                                        "country_or_region", "local")
    field[["image_id", "species", "country", "place_guess", "latitude", "longitude", "observer",
           "nearest_site", "nearest_site_km", "coord_precision"]].to_csv(results / "field_nearest_site.csv", index=False)

    # One-degree grid, observer-normalised: weight each image by 1/(images from same observer in same cell).
    cell = field["latitude"].round().astype(int).astype(str) + "," + field["longitude"].round().astype(int).astype(str)
    field["grid_cell"] = cell
    counts = field.groupby(["grid_cell", "observer"])["image_id"].transform("count")
    field["obs_weight"] = 1.0 / counts
    grid = field.groupby("grid_cell").agg(n_images=("image_id", "size"), n_observers=("observer", "nunique"),
                                          observer_weight=("obs_weight", "sum"),
                                          latitude=("latitude", "mean"), longitude=("longitude", "mean")).reset_index()
    grid.to_csv(results / "spatial_grid.csv", index=False)

    summary = {
        "n_field": int(len(field)),
        "n_sites": int(len(sites)),
        "precision_mix": field["coord_precision"].value_counts().to_dict(),
        "sites": sites.to_dict(orient="records"),
    }
    for band in SITE_BANDS_KM:
        summary[f"field_within_{band}km"] = int((field["nearest_site_km"] <= band).sum())
        summary[f"field_share_within_{band}km"] = float((field["nearest_site_km"] <= band).mean())
        summary[f"local_coord_within_{band}km"] = int(((field["nearest_site_km"] <= band) & (field["coord_precision"] == "local")).sum())
    summary["field_by_nearest_site"] = field["nearest_site"].value_counts().to_dict()
    summary["observers_within_50km"] = int(field.loc[field["nearest_site_km"] <= 50, "observer"].nunique())
    summary["countries_within_50km"] = sorted(field.loc[field["nearest_site_km"] <= 50, "country"].unique().tolist())
    summary["median_nearest_site_km"] = float(field["nearest_site_km"].median())
    summary["n_grid_cells"] = int(len(grid))

    # Descriptive permutation check: are high-scoring field images closer to published sites than expected?
    score_path = results / "per_image_scores.csv"
    if score_path.exists():
        scores = pd.read_csv(score_path)
        for model in ["clip_vitb32", "bioclip_v1"]:
            col = f"{model}_logreg_C1_full"
            if col not in scores.columns:
                continue
            merged = field.merge(scores[["image_id", col, f"{model}_zs_ensemble"]], on="image_id", how="left")
            for colname, tag in [(col, "probe"), (f"{model}_zs_ensemble", "zero_shot")]:
                vals = merged[colname].to_numpy()
                d = merged["nearest_site_km"].to_numpy()
                top = vals >= np.quantile(vals, 0.95)
                rng = np.random.default_rng(SEED)
                obs = float(d[top].mean())
                null = np.array([d[rng.choice(len(d), size=int(top.sum()), replace=False)].mean() for _ in range(2000)])
                summary.setdefault("proximity_permutation", {})[f"{model}_{tag}"] = {
                    "top5pct_mean_km": obs, "all_mean_km": float(d.mean()),
                    "null_mean_km": float(null.mean()), "p_one_sided_closer": float((null <= obs).mean())}
                # flag rate within 50 km vs beyond
                thr = np.quantile(merged.loc[merged["dataset"] == "field", colname].to_numpy(), 0.95) if "dataset" in merged else np.quantile(vals, 0.95)
                summary["proximity_permutation"][f"{model}_{tag}"]["flag_rate_within_50km"] = float((vals[d <= 50] >= thr).mean()) if (d <= 50).any() else None
                summary["proximity_permutation"][f"{model}_{tag}"]["flag_rate_beyond_50km"] = float((vals[d > 50] >= thr).mean()) if (d > 50).any() else None

    # Panels with site coordinates for the map
    lesion_sites = lesions[["image_id", "label", "species", "country", "site"]].drop_duplicates()
    panel_sites = []
    for (site, country), grp in lesion_sites.groupby(["site", "country"]):
        match = sites[sites["site"] == site]
        if len(match):
            panel_sites.append({"site": site, "country": country, "latitude": float(match.iloc[0]["latitude"]),
                                "longitude": float(match.iloc[0]["longitude"]), "n_panels": int(len(grp)),
                                "n_yaws": int((grp["label"] == "yaws_like").sum()),
                                "n_leprosy": int((grp["label"] == "leprosy_like").sum())})
    summary["panel_sites"] = panel_sites
    (results / "spatial_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sites", "panel_sites")}, indent=2, default=float))


if __name__ == "__main__":
    main()
