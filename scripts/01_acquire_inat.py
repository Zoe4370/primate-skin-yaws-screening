#!/usr/bin/env python3
"""Acquire the field-image background set from iNaturalist Open Data.

The script is deterministic: page sampling and quota selection use seed 42.
Only research-grade observations with a photo under CC0, CC BY, CC BY-NC,
CC BY-SA or CC BY-NC-SA are eligible. Images are reduced to <= 448 px on the
long side and saved as JPEG so the public benchmark stays small.

Run from the repository root:
    python scripts/01_acquire_inat.py --raw-dir work/field_raw --out-dir data/field
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps

API = "https://api.inaturalist.org/v1/observations"
ALLOWED = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
ALLOWED_SET = set(ALLOWED.split(","))
UA = "PrimateSkinResearch/1.0 (open research; gumisezoefaith@gmail.com)"
SEED = 42

# Species and countries occur in the yaws-in-wild-primates literature.
TAXA = {
    "Pan troglodytes": 43577,
    "Papio anubis": 74832,
    "Papio papio": 74833,
    "Papio cynocephalus": 67683,
    "Chlorocebus sabaeus": 74190,
    "Piliocolobus tephrosceles": 502997,
    "Piliocolobus badius": 1368499,
    "Cercocebus atys": 566523,
    "Allochrocebus lhoesti": 566540,
    "Cercopithecus mitis": 43486,
    "Cercopithecus mona": 43474,
    "Cercopithecus campbelli": 566529,
    "Papio hamadryas": 43535,
    "Gorilla gorilla": 43580,
}
PLACES = {
    "Guinea": 8512,
    "Uganda": 6968,
    "Tanzania": 7144,
    "Côte d'Ivoire": 8004,
    "Senegal": 6845,
    "Guinea-Bissau": 8513,
    "Rwanda": 7142,
    "Kenya": 7042,
    "Cameroon": 7546,
    "Sierra Leone": 7487,
    "Liberia": 8514,
}
# Extra countries are only searched for species with confirmed populations there.
EXTRA_ONLY = {
    "Cameroon": {"Pan troglodytes", "Gorilla gorilla", "Cercopithecus mona"},
    "Sierra Leone": {"Pan troglodytes", "Cercopithecus campbelli"},
    "Liberia": {"Pan troglodytes", "Cercopithecus campbelli"},
}
TARGET_N = 1500


def request_json(session: requests.Session, params: dict, tries: int = 5) -> dict:
    for attempt in range(tries):
        response = session.get(API, params=params, timeout=45)
        if response.status_code == 429:
            time.sleep(12 + 6 * attempt)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"iNaturalist API kept rate-limiting: {params}")


def get_quotas(session: requests.Session) -> dict[str, int]:
    """Count eligible observations per stratum and allocate 1,500 fairly."""
    counts: dict[str, int] = {}
    for species, taxon_id in TAXA.items():
        for country, place_id in PLACES.items():
            if species not in EXTRA_ONLY.get(country, {species}):
                continue
            params = {
                "taxon_id": taxon_id,
                "place_id": place_id,
                "photos": "true",
                "quality_grade": "research",
                "photo_license": ALLOWED,
                "per_page": 1,
            }
            n = int(request_json(session, params).get("total_results", 0))
            if n:
                counts[f"{species}|{country}"] = n
            time.sleep(0.25)

    quotas = {key: min(n, 2) for key, n in counts.items()}
    # Greedy square-root fairness keeps rare species/countries represented.
    while sum(quotas.values()) < TARGET_N:
        candidates = [k for k, n in counts.items() if quotas[k] < min(n, 90)]
        if not candidates:
            break
        key = max(candidates, key=lambda k: math.sqrt(counts[k]) / (quotas[k] + 1.5))
        quotas[key] += 1
    while sum(quotas.values()) < TARGET_N:
        candidates = [k for k, n in counts.items() if quotas[k] < counts[k]]
        if not candidates:
            break
        key = max(candidates, key=lambda k: (counts[k] - quotas[k]) / (quotas[k] + 1))
        quotas[key] += 1
    return counts, quotas


def pick_pages(total: int, per_page: int = 200, max_pages: int = 4) -> list[int]:
    pages = max(1, math.ceil(total / per_page))
    if pages <= max_pages:
        return list(range(1, pages + 1))
    picks = sorted({1 + round(i * (pages - 1) / (max_pages - 1)) for i in range(max_pages)})
    return picks


def fetch_rows(quotas: dict[str, int], counts: dict[str, int]) -> list[dict]:
    rng = random.Random(SEED)
    session = requests.Session()
    session.headers["User-Agent"] = UA
    rows: list[dict] = []
    for stratum, quota in quotas.items():
        species, country = stratum.split("|")
        pages = pick_pages(min(counts[stratum], 800))
        candidates: dict[int, dict] = {}
        for page in pages:
            params = {
                "taxon_id": TAXA[species],
                "place_id": PLACES[country],
                "photos": "true",
                "quality_grade": "research",
                "photo_license": ALLOWED,
                "per_page": 200,
                "page": page,
                "order_by": "id",
                "order": "desc",
            }
            payload = request_json(session, params)
            for obs in payload.get("results", []):
                candidates[obs["id"]] = obs
            time.sleep(0.3)
        chosen = rng.sample(sorted(candidates), k=min(quota, len(candidates)))
        for obs_id in chosen:
            obs = candidates[obs_id]
            photos = [p for p in obs.get("photos", []) if p.get("license_code") in ALLOWED_SET]
            if not photos:
                continue
            photo = photos[0]
            loc = (obs.get("location") or "").split(",")
            try:
                lat, lon = float(loc[0]), float(loc[1])
            except (ValueError, IndexError):
                lat = lon = None
            rows.append(
                {
                    "observation_id": obs["id"],
                    "photo_id": photo["id"],
                    "species": species,
                    "common_name": (obs.get("taxon") or {}).get("preferred_common_name", ""),
                    "country": country,
                    "place_guess": obs.get("place_guess") or "",
                    "latitude": lat,
                    "longitude": lon,
                    "observed_on": obs.get("observed_on") or "",
                    "observer": (obs.get("user") or {}).get("login", ""),
                    "license": photo.get("license_code", ""),
                    "attribution": photo.get("attribution", ""),
                    "photo_page": f"https://www.inaturalist.org/photos/{photo['id']}",
                    "observation_page": f"https://www.inaturalist.org/observations/{obs['id']}",
                    "source": "iNaturalist Open Data",
                    "photo_url_medium": photo["url"].replace("/square.", "/medium."),
                }
            )
        print(f"{stratum:45s} quota={quota:3d} fetched={len(candidates):4d}", flush=True)
    return rows


def download_one(row: dict, raw_dir: Path, out_dir: Path) -> dict | None:
    filename = f"inat_{row['observation_id']}.jpg"
    raw_path = raw_dir / filename
    out_path = out_dir / filename
    if not out_path.exists():
        if not raw_path.exists():
            response = requests.get(row["photo_url_medium"], timeout=60,
                                    headers={"User-Agent": UA})
            response.raise_for_status()
            raw_path.write_bytes(response.content)
        try:
            with Image.open(raw_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((448, 448), Image.Resampling.LANCZOS)
                image.save(out_path, "JPEG", quality=82, optimize=True)
        except Exception as exc:  # unreadable or non-image payload
            print("BAD", filename, exc, flush=True)
            return None
    with Image.open(out_path) as image:
        width, height = image.size
    if min(width, height) < 160:
        out_path.unlink(missing_ok=True)
        return None
    row = dict(row)
    row["filename"] = f"field/images/{filename}"
    row["width"] = width
    row["height"] = height
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="work/field_raw")
    parser.add_argument("--out-dir", default="data/field")
    args = parser.parse_args()
    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = UA
    counts, quotas = get_quotas(session)
    print(f"strata={len(counts)} available={sum(counts.values())} target={sum(quotas.values())}")
    rows = fetch_rows(quotas, counts)
    print(f"selected={len(rows)}")

    kept: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(download_one, row, raw_dir, out_dir / "images"): row for row in rows}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result:
                kept.append(result)
            if i % 150 == 0:
                print(f"downloaded {i}/{len(rows)} kept={len(kept)}", flush=True)

    df = pd.DataFrame(kept).sort_values(["species", "country", "observation_id"]).reset_index(drop=True)
    df.insert(0, "image_id", [f"FIELD_{i:04d}" for i in range(1, len(df) + 1)])
    df["group_id"] = "obs_" + df["observation_id"].astype(str)
    df["label"] = "field_unlabelled"
    df.to_csv(out_dir / "field_metadata.csv", index=False)
    meta = {
        "seed": SEED,
        "target": TARGET_N,
        "available_eligible_observations": int(sum(counts.values())),
        "strata": len(counts),
        "requested": len(rows),
        "downloaded": len(df),
        "species": int(df["species"].nunique()),
        "countries": int(df["country"].nunique()),
        "observers": int(df["observer"].nunique()),
        "licenses": df["license"].value_counts().to_dict(),
        "accessed": time.strftime("%Y-%m-%d"),
    }
    (out_dir / "acquisition_summary.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
