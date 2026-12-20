#!/usr/bin/env python3
"""Acquire the sarcoptic-mange feasibility dataset from iNaturalist.

Labels are observer reports, not veterinary or laboratory confirmation:

Positive ("mange_reported") observations of coyote (Canis latrans),
red fox (Vulpes vulpes) and gray fox (Urocyon cinereoargenteus):
  * members of iNaturalist project 205334 "North American Fox Mange Project"
  * OR iNaturalist full-text search hits for "mange", "sarcoptic", "scabies"
    (restricted to the species and to the United States or Canada)
  * OR a description/tag regular expression for mange-like terms.

Control ("control_unlabelled") observations: research-grade photos of the
same species in the United States or Canada, under an allowed licence, with
no mange-like word in the description or tags and no membership in disease
projects. Controls are sampled deterministically (seed 42) to the same
species x country counts as the positives. They are not confirmed healthy.

Only photos under CC0, CC BY, CC BY-NC, CC BY-SA or CC BY-NC-SA are used.
Images are reduced to <= 448 px on the long side and saved as JPEG.

Usage (from the repository root):
    python mange/pipeline/01_acquire_mange.py --out-dir mange/data
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
API = "https://api.inaturalist.org/v1/observations"
ALLOWED = "cc0,cc-by,cc-by-nc,cc-by-sa,cc-by-nc-sa"
ALLOWED_SET = set(ALLOWED.split(","))
UA = "MangeScreenResearch/1.0 (open research; gumisezoefaith@gmail.com)"
SEED = 42
TARGET_N = 1000  # default total controls; replaced by species x country match

TAXA = {
    "Canis latrans": 42051,
    "Vulpes vulpes": 42069,
    "Urocyon cinereoargenteus": 42076,
}
SPECIES_BASE = {v: k for k, v in TAXA.items()}
PLACES = {"US": 1, "CA": 6712}
MANGE_PROJECT = 205334
DISEASE_PROJECTS = {205334, 23755, 76651}
KEYWORDS = ["mange", "sarcoptic", "scabies"]
MANGE_RX = re.compile(r"\b(mange|mangey|mange-like|sarcopt\w*|scabies|scabetic|mange mite\w*)\b", re.I)
NEG_RX = re.compile(
    r"\b(mange|mangey|sarcopt\w*|scabies|scabetic|mite\w*|disease[d]?|lesion\w*|sick|ill|wound\w*|injur\w*|"
    r"rabies|rabid|distemper|hair ?loss|alopecia|parasit\w*|infection|infected|tumor|tumour|cancer)\b",
    re.I,
)


def request_json(session: requests.Session, params: dict, tries: int = 5) -> dict:
    for attempt in range(tries):
        response = session.get(API, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(12 + 6 * attempt)
            continue
        if response.status_code == 422:
            raise RuntimeError(f"iNaturalist rejected parameters: {params}")
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"iNaturalist API kept rate-limiting: {params}")


def text_of(obs: dict) -> str:
    return " ".join([obs.get("description") or "", " ".join(obs.get("tags") or []),
                     obs.get("species_guess") or ""])


def base_species(obs: dict) -> str | None:
    name = (obs.get("taxon") or {}).get("name") or ""
    for sp in TAXA:
        if name == sp or name.startswith(sp + " "):
            return sp
    return None


def project_ids(obs: dict) -> list[int]:
    return [po.get("project", {}).get("id") for po in obs.get("project_observations", [])]


def first_allowed_photo(obs: dict):
    for photo in obs.get("photos", []):
        if photo.get("license_code") in ALLOWED_SET:
            return photo
    return None


def parse_location(obs: dict):
    loc = (obs.get("location") or "").split(",")
    try:
        return float(loc[0]), float(loc[1])
    except (ValueError, IndexError):
        return None, None


def state_from_place(place: str, country: str) -> str:
    """Coarse state/province key from a free-text place_guess (may be empty)."""
    if not place:
        return ""
    parts = [p.strip() for p in place.split(",")]
    if country == "US":
        # Common patterns: "City, ST, US" / "City, ST, USA" / "ST, US"
        for tok in reversed(parts[:-1]):
            t = tok.strip().upper()
            if len(t) == 2 and t.isalpha() and t not in ("US", "CA"):
                return t
        return ""
    for tok in reversed(parts[:-1]):
        t = tok.strip()
        if len(t) == 2 and t.isalpha() and t.upper() not in ("CA", "US"):
            return t.upper()
    return ""


def pick_pages(total: int, per_page: int = 200, max_pages: int = 12) -> list[int]:
    """Pick deterministic pages inside iNaturalist's 10,000-record result window."""
    pages = max(1, math.ceil(min(total, 10_000) / per_page))
    if pages <= max_pages:
        return list(range(1, pages + 1))
    picks = sorted({1 + round(i * (pages - 1) / (max_pages - 1)) for i in range(max_pages)})
    return picks


def fetch_positive_obs(session: requests.Session) -> tuple[dict[int, dict], dict]:
    obs: dict[int, dict] = {}
    log = []
    # 1) Mange project
    page = 1
    while True:
        payload = request_json(session, {"project_id": MANGE_PROJECT, "per_page": 200, "page": page,
                                         "order_by": "id", "order": "asc"})
        for o in payload.get("results", []):
            obs.setdefault(o["id"], o)
        log.append({"source": f"project_{MANGE_PROJECT}", "page": page, "got": len(payload.get("results", [])),
                    "total": payload.get("total_results")})
        if len(payload.get("results", [])) < 200 or page >= 5:
            break
        page += 1
        time.sleep(0.3)
    # 2) Keyword search per species x place
    for species, taxon_id in TAXA.items():
        for country, place_id in PLACES.items():
            for q in KEYWORDS:
                payload = request_json(session, {"taxon_id": taxon_id, "place_id": place_id, "q": q,
                                                 "per_page": 1})
                total = int(payload.get("total_results", 0))
                if not total:
                    continue
                pages = pick_pages(total, 200, max_pages=5)
                for page in pages:
                    payload = request_json(session, {"taxon_id": taxon_id, "place_id": place_id, "q": q,
                                                     "per_page": 200, "page": page,
                                                     "order_by": "id", "order": "asc"})
                    for o in payload.get("results", []):
                        obs.setdefault(o["id"], o)
                    time.sleep(0.25)
                log.append({"source": f"kw:{q}|{species}|{country}", "pages": pages, "total": total})
                time.sleep(0.25)
    return obs, {"positive_queries": log}


def fetch_negative_pool(session: requests.Session, species: str, country: str,
                        excluded_ids: set[int], max_pages: int = 12) -> dict[int, dict]:
    taxon_id = TAXA[species]
    place_id = PLACES[country]
    base = {"taxon_id": taxon_id, "place_id": place_id, "photos": "true", "quality_grade": "research",
            "photo_license": ALLOWED}
    total = int(request_json(session, dict(base, per_page=1)).get("total_results", 0))
    pages = pick_pages(total, 200, max_pages)
    pool: dict[int, dict] = {}
    for page in pages:
        payload = request_json(session, dict(base, per_page=200, page=page, order_by="id", order="asc"))
        for o in payload.get("results", []):
            if o["id"] in excluded_ids or o["id"] in pool:
                continue
            if base_species(o) != species:
                continue
            if any(pid in DISEASE_PROJECTS for pid in project_ids(o)):
                continue
            if NEG_RX.search(text_of(o)):
                continue
            if not first_allowed_photo(o):
                continue
            pool[o["id"]] = o
        time.sleep(0.25)
    return pool


def row_from_obs(obs: dict, label: str, evidence: str, species: str, country: str) -> dict | None:
    photo = first_allowed_photo(obs)
    if not photo:
        return None
    lat, lon = parse_location(obs)
    return {
        "observation_id": obs["id"],
        "photo_id": photo["id"],
        "label": label,
        "label_evidence": evidence,
        "species": species,
        "taxon_name": (obs.get("taxon") or {}).get("name", ""),
        "common_name": (obs.get("taxon") or {}).get("preferred_common_name", ""),
        "country": country,
        "state": state_from_place(obs.get("place_guess") or "", country),
        "place_guess": obs.get("place_guess") or "",
        "latitude": lat,
        "longitude": lon,
        "observed_on": obs.get("observed_on") or "",
        "observer": (obs.get("user") or {}).get("login", ""),
        "quality_grade": obs.get("quality_grade") or "",
        "license": photo.get("license_code", ""),
        "attribution": photo.get("attribution", ""),
        "photo_page": f"https://www.inaturalist.org/photos/{photo['id']}",
        "observation_page": f"https://www.inaturalist.org/observations/{obs['id']}",
        "source": "iNaturalist Open Data",
        "group_id": f"obs_{obs['id']}",
        "in_mange_project": MANGE_PROJECT in project_ids(obs),
        "description_excerpt": (obs.get("description") or "")[:240].replace("\n", " ").strip(),
        "n_photos": len(obs.get("photos", [])),
        "photo_url_medium": photo["url"].replace("/square.", "/medium."),
    }


def download_one(row: dict, raw_dir: Path, out_dir: Path) -> dict | None:
    filename = f"mange_{row['observation_id']}.jpg"
    raw_path = raw_dir / filename
    out_path = out_dir / filename
    if not out_path.exists():
        if not raw_path.exists():
            response = requests.get(row["photo_url_medium"], timeout=60, headers={"User-Agent": UA})
            response.raise_for_status()
            raw_path.write_bytes(response.content)
        try:
            with Image.open(raw_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((448, 448), Image.Resampling.LANCZOS)
                image.save(out_path, "JPEG", quality=82, optimize=True)
        except Exception as exc:
            print("BAD", filename, exc, flush=True)
            return None
    with Image.open(out_path) as image:
        width, height = image.size
    if min(width, height) < 160:
        out_path.unlink(missing_ok=True)
        return None
    row = dict(row)
    row["filename"] = f"images/{filename}"
    row["width"] = width
    row["height"] = height
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(ROOT / "work/mange_raw"))
    parser.add_argument("--out-dir", default=str(ROOT / "mange/data"))
    parser.add_argument("--neg-per-pos", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers["User-Agent"] = UA
    rng = __import__("random").Random(args.seed)

    # ---------------- positives
    pos_obs, logs = fetch_positive_obs(session)
    positive_rows: list[dict] = []
    seen_photo_urls = set()
    for obs in pos_obs.values():
        species = base_species(obs)
        if species is None:
            continue
        # Place membership from the observation itself (US/CA) when available.
        pid = project_ids(obs)
        country = "US" if obs.get("place_id") == 1 else ("CA" if obs.get("place_id") == 6712 else "")
        if not country:
            pg = (obs.get("place_guess") or "").lower()
            if any(tok in pg for tok in ["usa", "united states", ", us", " us"]):
                country = "US"
            elif "canada" in pg or ", ca" in pg:
                country = "CA"
        in_project = MANGE_PROJECT in pid
        text_match = bool(MANGE_RX.search(text_of(obs)))
        if not (in_project or text_match):
            # hit came from iNaturalist search but the visible text has no term; keep only if project or text
            continue
        if country not in PLACES:
            # Coordinates can still place North American records whose place text is imprecise.
            lat, lon = parse_location(obs)
            if lat is not None and 14 <= lat <= 72 and -170 <= lon <= -50:
                country = "CA" if lat > 49 and lon < -95 else "US"
            else:
                continue
        evidence = "+".join(x for x in ["project" if in_project else "", "text" if text_match else ""] if x)
        row = row_from_obs(obs, "mange_reported", evidence, species, country)
        if row:
            if row["photo_url_medium"] in seen_photo_urls:
                continue
            seen_photo_urls.add(row["photo_url_medium"])
            positive_rows.append(row)
    print(f"positive candidates: {len(positive_rows)}", flush=True)

    # ---------------- controls, matched to positive species x country counts
    pos_counts = pd.Series([(r["species"], r["country"]) for r in positive_rows]).value_counts().to_dict()
    excluded = set(pos_obs)
    negative_rows: list[dict] = []
    for (species, country), n_pos in sorted(pos_counts.items()):
        want = int(round(n_pos * args.neg_per_pos))
        if want <= 0:
            continue
        pool = fetch_negative_pool(session, species, country, excluded)
        ids = sorted(pool)
        rng.shuffle(ids)
        chosen = ids[:want]
        for oid in chosen:
            row = row_from_obs(pool[oid], "control_unlabelled", "research_grade_no_disease_text", species, country)
            if row:
                negative_rows.append(row)
        print(f"controls {species} {country}: want={want} pool={len(pool)} chosen={len(chosen)}", flush=True)
        time.sleep(0.3)

    all_rows = positive_rows + negative_rows
    print(f"total candidates: {len(all_rows)} (pos={len(positive_rows)}, neg={len(negative_rows)})", flush=True)

    # ---------------- download
    kept: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool_ex:
        futures = {pool_ex.submit(download_one, row, raw_dir, out_dir / "images"): row for row in all_rows}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if result:
                kept.append(result)
            if i % 200 == 0:
                print(f"downloaded {i}/{len(all_rows)} kept={len(kept)}", flush=True)

    df = pd.DataFrame(kept)
    df = df.sort_values(["label", "species", "country", "observation_id"]).reset_index(drop=True)
    df.insert(0, "image_id", [f"MNG_{i:04d}" for i in range(1, len(df) + 1)])
    df.to_csv(out_dir / "mange_metadata.csv", index=False)

    def pairs(frame: pd.DataFrame, cols: list[str]) -> dict:
        return {f"{a}|{b}": int(v) for (a, b), v in frame.groupby(cols).size().items()}

    summary = {
        "seed": args.seed,
        "accessed": time.strftime("%Y-%m-%d"),
        "positive_rule": "project 205334 OR description/tag regex (mange|mangey|sarcoptic*|scabies|scabetic)",
        "control_rule": "research grade, no disease word, not in listed disease projects, same species x country quota",
        "positives_candidates": int(len(positive_rows)),
        "controls_candidates": int(len(negative_rows)),
        "downloaded": int(len(df)),
        "downloaded_by_label": {str(k): int(v) for k, v in df["label"].value_counts().items()},
        "downloaded_by_species": pairs(df, ["label", "species"]),
        "downloaded_by_country": pairs(df, ["label", "country"]),
        "positive_evidence": {str(k): int(v) for k, v in
                              df.loc[df["label"] == "mange_reported", "label_evidence"].value_counts().items()},
        "quality_grade": pairs(df, ["label", "quality_grade"]),
        "licenses": pairs(df, ["label", "license"]),
        "observers": int(df["observer"].nunique()),
        "date_min": df["observed_on"].min(), "date_max": df["observed_on"].max(),
        "queries": logs,
    }
    (out_dir / "acquisition_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "queries"}, indent=2, default=str))


if __name__ == "__main__":
    main()
