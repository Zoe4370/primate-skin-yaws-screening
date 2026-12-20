#!/usr/bin/env python3
"""Download the open-access source figures and crop individual image panels.

This produces the small, expert-described lesion set used in the paper:
  * 26 yaws-like / treponemal lesion panels from 6 open-access sources
  * 7 leprosy lesion panels from Hockings et al. 2021 (external confuser set)

Every output is a panel from a figure, not a new photograph. Cropping is the
only image modification. Attribution and licence are kept in the CSV.

Run from the repository root:
    python scripts/02_prepare_lesions.py --raw-dir work/lesion_raw --out-dir data/lesions
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

UA = "PrimateSkinResearch/1.0 (open research; gumisezoefaith@gmail.com)"

SOURCES = {
    "mubemba2020": "https://wwwnc.cdc.gov/eid/images/19-1713-F1.jpg",
    "goldberg2025": "https://wwwnc.cdc.gov/eid/images/24-1562-F1.jpg",
    "chuma2018": "https://wwwnc.cdc.gov/eid/images/18-0037-F2.jpg",
    "knauf2015": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/fcde/4654574/77be3d4e62b5/pone.0143100.g002.jpg",
    "ramon2026_main": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/4b01/13823895/6d01d9da60f7/10393_2026_1799_Fig3_HTML.webp",
    "ramon2026_supp": "https://static-content.springer.com/esm/art%3A10.1007%2Fs10393-026-01799-1/MediaObjects/10393_2026_1799_MOESM1_ESM.docx",
    "labarrere2026": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/f59f/13571651/55fad10f4b49/gr5.webp",
    "hockings2021": "https://cdn.ncbi.nlm.nih.gov/pmc/blobs/a3af/8550970/8bb09da6c284/41586_2021_3968_Fig1_HTML.jpg",
}

LICENSES = {
    "cc_by": ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "pdm": ("Public domain (CDC EID)", "https://wwwnc.cdc.gov/eid/page/copyright-and-disclaimers"),
}

# Each record: raw source key, crop box (left, top, right, bottom), and metadata.
PANELS = [
    # --- Mubemba et al. 2020, EID 26(6):1283-1286, Guinea -------------------
    dict(id="YL_001", src="mubemba2020", box=(0, 0, 519, 692), panel="A", label="yaws_like",
         species="Pan troglodytes verus", country="Guinea", site="Sangaredi",
         setting="necropsy photograph", body_site="orofacial", group="Mubemba2020_A",
         caption="Yaws-like orofacial lesions in an adult female chimpanzee found in the Sangaredi area.",
         credit="Mubemba et al. 2020, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/26/6/19-1713_article"),
    dict(id="YL_002", src="mubemba2020", box=(523, 0, 900, 370), panel="B", label="yaws_like",
         species="Pan troglodytes verus", country="Guinea", site="Haut Niger National Park",
         setting="camera trap", body_site="orofacial", group="Mubemba2020_B",
         caption="Camera-trap image of an adult chimpanzee with yaws-like lesions.",
         credit="Mubemba et al. 2020, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/26/6/19-1713_article"),
    dict(id="YL_003", src="mubemba2020", box=(523, 374, 900, 692), panel="C", label="yaws_like",
         species="Pan troglodytes verus", country="Guinea", site="Haut Niger National Park",
         setting="camera trap", body_site="orofacial", group="Mubemba2020_C",
         caption="Camera-trap image of a juvenile chimpanzee with yaws-like lesions.",
         credit="Mubemba et al. 2020, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/26/6/19-1713_article"),
    # --- Goldberg et al. 2025, EID 31(4):799-803, Kibale NP, Uganda ----------
    dict(id="YL_004", src="goldberg2025", box=(0, 0, 449, 449), panel="A", label="yaws_like",
         species="Papio anubis", country="Uganda", site="Kibale National Park",
         setting="field photograph", body_site="nose/muzzle", group="Goldberg2025_A",
         caption="Adult olive baboon with an erosive lesion on the nose.",
         credit="Jessica Rothman / Goldberg et al. 2025, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/31/4/24-1562_article"),
    dict(id="YL_005", src="goldberg2025", box=(452, 0, 900, 449), panel="B", label="yaws_like",
         species="Pan troglodytes schweinfurthii", country="Uganda", site="Kibale National Park",
         setting="field photograph", body_site="face/muzzle", group="Goldberg2025_B",
         caption="Juvenile eastern chimpanzee with papules and crusting on the face.",
         credit="Kevin Lee / Goldberg et al. 2025, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/31/4/24-1562_article"),
    dict(id="YL_006", src="goldberg2025", box=(0, 452, 449, 900), panel="C", label="yaws_like",
         species="Allochrocebus lhoesti", country="Uganda", site="Kibale National Park",
         setting="field photograph", body_site="nose/muzzle", group="Goldberg2025_C",
         caption="Adult L'Hoest's monkey with an eroded or missing nose.",
         credit="Nancy Stevens / Goldberg et al. 2025, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/31/4/24-1562_article"),
    dict(id="YL_007", src="goldberg2025", box=(452, 452, 900, 900), panel="D", label="yaws_like",
         species="Piliocolobus tephrosceles", country="Uganda", site="Kibale National Park",
         setting="field photograph", body_site="hand", group="Goldberg2025_D",
         caption="Adult Ugandan red colobus with ulcerative lesions on the hand.",
         credit="Alicia Rich / Goldberg et al. 2025, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/31/4/24-1562_article"),
    # --- Chuma et al. 2018, EID 24(6):1002-1009, Tanzania --------------------
    dict(id="YL_008", src="chuma2018", box=(0, 0, 600, 420), panel="A", label="yaws_like",
         species="Papio anubis", country="Tanzania", site="Lake Manyara National Park",
         setting="clinical photograph", body_site="anogenital", group="Chuma2018_A",
         caption="Anogenital lesions in an olive baboon at Lake Manyara National Park.",
         credit="Chuma et al. 2018, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/24/6/18-0037_article"),
    dict(id="YL_009", src="chuma2018", box=(0, 424, 600, 849), panel="B", label="yaws_like",
         species="Papio anubis", country="Tanzania", site="Tarangire National Park",
         setting="clinical photograph", body_site="orofacial", group="Chuma2018_B",
         caption="Destructive facial lesions in an olive baboon at Tarangire National Park.",
         credit="Chuma et al. 2018, Emerging Infectious Diseases (CDC)", license="pdm",
         source_url="https://wwwnc.cdc.gov/eid/article/24/6/18-0037_article"),
    # --- Knauf et al. 2015, PLOS ONE 10(11):e0143100, Senegal ---------------
    dict(id="YL_010", src="knauf2015", box=(0, 0, 750, 1125), panel="single", label="yaws_like",
         species="Chlorocebus sabaeus", country="Senegal", site="Niokolo-Koba National Park",
         setting="field photograph", body_site="orofacial", group="Knauf2015_A",
         caption="Adult green monkey with facial lesions resembling tertiary human yaws.",
         credit="Knauf et al. 2015, PLOS ONE", license="cc_by",
         source_url="https://doi.org/10.1371/journal.pone.0143100"),
    # --- Labarrere et al. 2026, iScience, Dindefelo, Senegal ----------------
    dict(id="YL_011", src="labarrere2026", box=(0, 0, 357, 903), panel="left", label="yaws_like",
         species="Pan troglodytes verus", country="Senegal", site="Dindefelo Community Nature Reserve",
         setting="video still", body_site="anogenital", group="Labarrere2026_F1",
         caption="Female 1, 25 April 2015: genital lesions consistent with treponemal infection.",
         credit="Labarrere et al. 2026, iScience (CC BY 4.0); footage by Jane Goodall Institute Spain",
         license="cc_by", source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC13571651/"),
    dict(id="YL_012", src="labarrere2026", box=(360, 0, 1182, 903), panel="middle", label="yaws_like",
         species="Pan troglodytes verus", country="Senegal", site="Dindefelo Community Nature Reserve",
         setting="video still", body_site="anogenital", group="Labarrere2026_F1",
         caption="Female 1, 25 April 2015: closer view of genital lesions consistent with treponemal infection.",
         credit="Labarrere et al. 2026, iScience (CC BY 4.0); footage by Jane Goodall Institute Spain",
         license="cc_by", source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC13571651/"),
    dict(id="YL_013", src="labarrere2026", box=(1184, 0, 1597, 903), panel="right", label="yaws_like",
         species="Pan troglodytes verus", country="Senegal", site="Dindefelo Community Nature Reserve",
         setting="video still", body_site="face", group="Labarrere2026_F1",
         caption="Female 1, 25 April 2015: marked facial treponemal depigmentation.",
         credit="Labarrere et al. 2026, iScience (CC BY 4.0); footage by Jane Goodall Institute Spain",
         license="cc_by", source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC13571651/"),
    # --- Hockings et al. 2021, Nature 598:652-656 (leprosy confuser set) -----
    dict(id="LP_001", src="hockings2021", box=(0, 0, 229, 282), panel="a", label="leprosy_like",
         species="Pan troglodytes verus", country="Guinea-Bissau", site="Cantanhez National Park",
         setting="camera trap", body_site="whole body", group="Hockings2021_Rita",
         caption="Rita: large hypopigmented nodules and disfigurement of face, ears, hands and feet.",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
    dict(id="LP_002", src="hockings2021", box=(232, 0, 460, 282), panel="b", label="leprosy_like",
         species="Pan troglodytes verus", country="Guinea-Bissau", site="Cantanhez National Park",
         setting="camera trap", body_site="limbs/trunk", group="Hockings2021_Rita",
         caption="Rita: extensive plaques on the limbs with hair loss.",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
    dict(id="LP_003", src="hockings2021", box=(462, 0, 694, 282), panel="c", label="leprosy_like",
         species="Pan troglodytes verus", country="Guinea-Bissau", site="Cantanhez National Park",
         setting="camera trap", body_site="face/limbs", group="Hockings2021_Brinkos",
         caption="Brinkos: large hypopigmented nodules covering the face and ears.",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
    dict(id="LP_004", src="hockings2021", box=(0, 287, 461, 595), panel="d", label="leprosy_like",
         species="Pan troglodytes verus", country="Côte d'Ivoire", site="Taï National Park",
         setting="camera trap", body_site="face", group="Hockings2021_Woodstock",
         caption="Woodstock: multiple hypopigmented nodules on ears, brow, eyelids, nostrils and lips.",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
    dict(id="LP_005", src="hockings2021", box=(466, 287, 694, 385), panel="e", label="leprosy_like",
         species="Pan troglodytes verus", country="Côte d'Ivoire", site="Taï National Park",
         setting="camera trap", body_site="hands", group="Hockings2021_Woodstock",
         caption="Woodstock: hypopigmentation and swelling of the hands with ulceration.",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
    dict(id="LP_006", src="hockings2021", box=(466, 391, 694, 491), panel="f", label="leprosy_like",
         species="Pan troglodytes verus", country="Côte d'Ivoire", site="Taï National Park",
         setting="camera trap", body_site="hands", group="Hockings2021_Woodstock",
         caption="Woodstock: claw hand with nail loss and abnormal posture.",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
    dict(id="LP_007", src="hockings2021", box=(466, 497, 694, 595), panel="g", label="leprosy_like",
         species="Pan troglodytes verus", country="Côte d'Ivoire", site="Taï National Park",
         setting="camera trap", body_site="anogenital", group="Hockings2021_Woodstock",
         caption="Woodstock: genital ulceration (clinical/genital content).",
         credit="Hockings et al. 2021, Nature (CC BY 4.0)", license="cc_by",
         source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8550970/"),
]

# Ramon et al. 2026: seven camera-trap panels (Fig. 3a-g) and six detail panels
# (Supplementary Fig. 1a-f). Panel 3h is a group-context image with no clear
# lesion and is therefore excluded.
RAMON_PANELS = [
    ("a", "A", "face/muzzle", (0, 0, 467, 392), "multiple round and elevated lesions, some ulcerated, on muzzle and brow ridge"),
    ("b", "B", "face/muzzle", (478, 0, 1057, 392), "two adjacent lesions on the upper muzzle, one visibly ulcerated"),
    ("c", "C", "limbs/hindquarters/tail", (1066, 0, 1599, 392), "lesion on left knee and numerous large ulcerated lesions on hindquarters and tail"),
    ("d", "D", "face/hands", (0, 400, 467, 842), "multiple round elevated facial lesions and ulcerated lesions on the digits"),
    ("e", "E", "tail/hindquarters", (478, 400, 1057, 842), "many large ulcerated lesions along tail, hindquarters and ischial callosities"),
    ("f", "F", "face/hindquarters/tail", (1066, 400, 1599, 842), "large round elevated lesion on left face and open wounds on ischial callosities and tail"),
    ("g", "G", "elbow/ear", (0, 850, 772, 1255), "lesion on right elbow and erythematous margin of right ear"),
]
RAMON_SUPP = [
    ("a", "A", "face/ear", (0, 0, 634, 641), "rounded and elevated lesions, some ulcerated, across muzzle and brow ridge; crusted ear-margin lesions"),
    ("b", "F", "muzzle", (639, 0, 1268, 641), "elevated lesion on the muzzle"),
    ("c", "E", "digits/ear", (1273, 0, 1748, 641), "ulcerated lesions on digits and crusted lesion on ear margin"),
    ("d", "C", "hands/feet", (0, 646, 634, 1240), "ulcerated lesions on surfaces and digits of hands and feet"),
    ("e", "B", "hindquarters", (639, 646, 1268, 1240), "multiple ulcerated lesions on hindquarters, including ischial callosities"),
    ("f", "F", "tail/hindquarters", (1273, 646, 1748, 1240), "many large ulcerated lesions along tail and hindquarters"),
]


def download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 1000:
        return
    response = requests.get(url, headers={"User-Agent": UA}, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)
    print(f"downloaded {path.name} ({len(response.content) / 1024:.0f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="work/lesion_raw")
    parser.add_argument("--out-dir", default="data/lesions")
    args = parser.parse_args()
    raw_dir, out_dir = Path(args.raw_dir), Path(args.out_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    raw_paths: dict[str, Path] = {}
    for key, url in SOURCES.items():
        suffix = ".docx" if url.endswith(".docx") else Path(url.split("?")[0]).suffix or ".jpg"
        path = raw_dir / f"{key}{suffix}"
        download(url, path)
        raw_paths[key] = path

    # The Ramon supplementary figure is the only image inside a DOCX.
    with zipfile.ZipFile(raw_paths["ramon2026_supp"]) as archive:
        image_names = [n for n in archive.namelist() if n.startswith("word/media/")]
        supp_image = raw_dir / "ramon2026_supp_figure1.jpg"
        supp_image.write_bytes(archive.read(sorted(image_names)[0]))
    raw_paths["ramon2026_supp_img"] = supp_image

    records = list(PANELS)
    for panel, individual, site, box, desc in RAMON_PANELS:
        records.append(dict(
            id="", src="ramon2026_main", box=box, panel=panel, label="yaws_like",
            species="Papio papio", country="Guinea-Bissau", site="Cantanhez National Park",
            setting="camera trap", body_site=site, group=f"Ramon2026_{individual}",
            caption=f"Individual {individual}: {desc}.",
            credit="Ramon et al. 2026, EcoHealth (CC BY 4.0)", license="cc_by",
            source_url="https://doi.org/10.1007/s10393-026-01799-1",
        ))
    for panel, individual, site, box, desc in RAMON_SUPP:
        records.append(dict(
            id="", src="ramon2026_supp_img", box=box, panel=f"S1{panel}", label="yaws_like",
            species="Papio papio", country="Guinea-Bissau", site="Cantanhez National Park",
            setting="camera trap", body_site=site, group=f"Ramon2026_{individual}",
            caption=f"Individual {individual}: {desc}.",
            credit="Ramon et al. 2026, EcoHealth, Supplementary Fig. 1 (CC BY 4.0)", license="cc_by",
            source_url="https://doi.org/10.1007/s10393-026-01799-1",
        ))

    # Stable IDs: YL_001.. and LP_001..; Ramon panels get the next YL numbers.
    out_rows = []
    counters = {"yaws_like": 0, "leprosy_like": 0}
    prefix = {"yaws_like": "YL", "leprosy_like": "LP"}
    for rec in records:
        counters[rec["label"]] += 1
        image_id = rec["id"] or f"{prefix[rec['label']]}_{counters[rec['label']]:03d}"
        raw_key = rec["src"]
        image_path = raw_paths["ramon2026_supp_img"] if raw_key == "ramon2026_supp_img" else raw_paths[raw_key]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            crop = image.crop(rec["box"])
            short = f"{rec['src'].replace('2026_main','2026').replace('2026_supp_img','2026supp')}"
            filename = f"{image_id}_{short}_{rec['panel']}.jpg"
            target = out_dir / "images" / filename
            crop.save(target, "JPEG", quality=92, optimize=True)
            width, height = crop.size
        lic_name, lic_url = LICENSES[rec["license"]]
        out_rows.append({
            "image_id": image_id,
            "filename": f"lesions/images/{filename}",
            "label": rec["label"],
            "source_key": rec["src"].replace("_img", ""),
            "species": rec["species"],
            "country": rec["country"],
            "site": rec["site"],
            "setting": rec["setting"],
            "body_site": rec["body_site"],
            "group_id": rec["group"],
            "panel": rec["panel"],
            "caption": rec["caption"],
            "credit": rec["credit"],
            "license": lic_name,
            "license_url": lic_url,
            "source_url": rec["source_url"],
            "modification": "Cropped from a multi-panel figure; no other edits",
            "raw_box": "|".join(map(str, rec["box"])),
            "width": width,
            "height": height,
        })

    df = pd.DataFrame(out_rows)
    df.to_csv(out_dir / "lesion_metadata.csv", index=False)
    print(df.groupby(["label", "source_key"]).size().to_string())
    print("total", len(df), "| unique groups", df["group_id"].nunique())


if __name__ == "__main__":
    main()
