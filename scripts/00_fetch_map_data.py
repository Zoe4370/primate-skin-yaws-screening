#!/usr/bin/env python3
"""Download the Natural Earth 1:110m country outlines used in the map figure.

Source: https://github.com/nvkelso/natural-earth-vector (public domain).
Usage: python scripts/00_fetch_map_data.py
"""
from __future__ import annotations

from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"
TARGET = ROOT / "data/external/ne_110m_admin_0_countries.geojson"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and TARGET.stat().st_size > 100_000:
        print("already present:", TARGET)
        return
    response = requests.get(URL, timeout=90)
    response.raise_for_status()
    TARGET.write_bytes(response.content)
    print(f"downloaded {TARGET} ({TARGET.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
