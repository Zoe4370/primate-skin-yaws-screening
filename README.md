# Looking for Yaws in the Open Image Commons

**A feasibility benchmark and confounding audit for vision-language screening of yaws-like skin lesions in wild primates.**

[![License: MIT (code only)](https://img.shields.io/badge/license-MIT%20(code%20only)-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/paper-Markdown-red.svg)](paper/paper.md)
[![Data](https://img.shields.io/badge/data-metadata%20%2B%20images-green.svg)](data/)

Public image collections do not yet support visual screening for yaws-like skin lesions in wild primates. A search of open-access papers, iNaturalist and Wikimedia Commons found 26 yaws-like panels, from 18 animals in 6 papers, below the 50–100 distinct images that a screening benchmark would need. The high scores that CLIP and BioCLIP reach on this material mostly reflect the style of publication photographs and confusion with leprosy. This repository holds the benchmark, the audit and the code.

![Feasibility of yaws-like images in open sources](paper/figures/fig1_feasibility.jpg)

## Key findings

| Question | CLIP ViT-B/32 | BioCLIP v1 (ViT-B/16) |
|:---|---:|---:|
| Zero-shot ensemble ROC-AUC (26 yaws-like vs 746 field-test) | 0.968 [0.939, 0.991] | 0.738 [0.642, 0.819] |
| Zero-shot single prompt pair ROC-AUC | 0.719 | 0.636 |
| Zero-shot prompt-pair range (36 pairs) | 0.523–0.971 | 0.507–0.748 |
| Sensitivity at 95% field specificity (ensemble) | 0.846 | 0.192 |
| Leprosy panels flagged at 95% field specificity (ensemble) | 7/7 (100%) | 2/7 (29%) |
| Logistic probe, leave-one-individual-out AUC | 0.982 | 0.895 |
| Probe sensitivity at 95% field specificity | 0.923 | 0.731 |
| Probe flags leprosy panels at 95% field specificity | 6/7 (86%) | 5/7 (71%) |
| Panel-vs-field *style* classifier AUC (no lesion label) | 1.000 | 0.992 |
| Leprosy-trained control flags yaws panels (never saw yaws) | 88.5% | 23.1% |
| Field images within 50 km of a published panel site | 351/1,500 (23.4%) | — |
| Highest-scoring field images with an obvious lesion on visual review | 0 of 10 | — |

Confidence intervals are 95% cluster-bootstrap intervals over yaws individuals and field observations. All field-specificity numbers are proxies: the iNaturalist images are unlabelled and not confirmed healthy. This is visual screening research, not diagnosis; no pathogen was confirmed and no veterinary expert re-scored the panels.

![Confounding audits](paper/figures/fig6_confounding.jpg)

## What is in this repository

| Path | Contents |
|:---|:---|
| [`paper/paper.md`](paper/paper.md) | Full research paper: abstract, plain-language summary, methods, results, tables, figures, limitations, references. Rendered PDF: [`paper/paper.pdf`](paper/paper.pdf) (18 pages, built by `scripts/09_build_pdf.py`) |
| [`paper/figures/`](paper/figures) | 10 paper figures |
| [`docs/assets/`](docs/assets) | Image gallery: contact sheet of all 33 lesion panels, 40-photo field sample, compact copies of all 33 panels (`docs/assets/lesions/`), tile heatmaps |
| [`data/field/`](data/field) | Full iNaturalist metadata (`field_metadata.csv`, 1,500 rows, 22 columns, with observer, licence, attribution and URLs) and `acquisition_summary.json` |
| [`data/derived/`](data/derived) | `manifest.csv`: the 1,533-row image table used by all scripts |
| [`data/lesions/`](data/lesions) | `lesion_metadata.csv`: all 33 panels (26 yaws-like + 7 leprosy) with captions, credits, licences, URLs |
| [`data/external/`](data/external) | Approximate coordinates of the 9 published panel sites; notes on the Natural Earth country outlines (download with `scripts/00_fetch_map_data.py`) |
| [`results/`](results) | Headline metrics, prompt-pair sensitivity, spatial summaries, leave-one-source-out folds, top flagged field images, per-image scores, tables, descriptive stats |
| [`scripts/`](scripts) | Pipeline, steps 00–10 |
| [`mange/`](mange/) | Second study: sarcoptic mange screening in coyotes and foxes from 1,906 iNaturalist photos (952 observer-reported + 954 matched controls), transfer tests, a browser demo at [mangesitevercel.vercel.app](https://mangesitevercel.vercel.app/), and the paper [`mange/mange_paper.pdf`](mange/mange_paper.pdf) |

### Data files: what is stored and what is rebuilt

- **Field photos (1,500)** are not stored here. `scripts/01_acquire_inat.py` rebuilds them from iNaturalist. `data/field/field_metadata.csv` gives, for every image, its observation ID, photo ID, species, country, coordinates, date, observer, licence and attribution string, so any photo can be traced on iNaturalist.
- **Lesion panels (33)** are crops from open-access figures. They are stored at reduced size in `docs/assets/lesions/` and shown in `docs/assets/lesion_contact_sheet.jpg`. `scripts/02_prepare_lesions.py` downloads the source figures and recreates every panel at full resolution with the same file names as `data/lesions/lesion_metadata.csv`.
- **Model embeddings** are not stored here; `scripts/03_extract_embeddings.py` rebuilds them (~5 minutes on CPU). The 1,533-row manifest (`data/derived/manifest.csv`), per-image scores (`results/per_image_scores.csv`, `results/field_nearest_site.csv`) and all summary tables are included in the repository.

### Dataset at a glance

**Lesion panels (33):** 26 `yaws_like` (18 individuals, 7 species, 6 papers, 5 countries) + 7 `leprosy_like` (3 chimpanzees, 2 sites) as a confuser set.

| Source | Label | Panels | Individuals | Licence |
|:---|:---|---:|---:|:---|
| Mubemba et al. 2020, *Emerg. Infect. Dis.* 26(6):1283–1286 | yaws-like | 3 | 3 | CDC public domain |
| Goldberg et al. 2025, *Emerg. Infect. Dis.* 31(4):799–803 | yaws-like | 4 | 4 | CDC public domain |
| Chuma et al. 2018, *Emerg. Infect. Dis.* 24(6):1002–1009 | yaws-like | 2 | 2 | CDC public domain |
| Knauf et al. 2015, *PLOS ONE* 10(11):e0143100 | yaws-like | 1 | 1 | CC BY 4.0 |
| Labarrere et al. 2026, *iScience* | yaws-like | 3 | 1 | CC BY 4.0 |
| Ramon et al. 2026, *EcoHealth* (Fig. 3a–g, Suppl. Fig. 1a–f) | yaws-like | 13 | 7 | CC BY 4.0 |
| Hockings et al. 2021, *Nature* 598:652–656 | leprosy-like | 7 | 3 | CC BY 4.0 |

Every panel is a crop from the published figure; cropping is the only edit. Full captions, credits and URLs are in [`data/lesions/lesion_metadata.csv`](data/lesions/lesion_metadata.csv).

**Field background set (1,500):** research-grade iNaturalist photos under CC0 / CC BY / CC BY-NC / CC BY-SA / CC BY-NC-SA, one per observation, 14 species, 11 countries, 769 observers, long side ≤ 448 px. Licence counts: CC BY-NC 1,252; CC BY 143; CC BY-SA 63; CC BY-NC-SA 23; CC0 19. These images are unlabelled (`field_unlabelled`), not a healthy set. In an informal 40-image check, 2 looked like illustrations and none showed an obvious open lesion. Observer, attribution, licence and URLs are in `field_metadata.csv`.

![Field set composition](paper/figures/fig2_field_composition.jpg)

**Spatial coverage:** only 23.4% of field images are within 50 km of one of the 9 published panel sites; 22.5% of records have country/region-level coordinates only.

![Map](paper/figures/fig8_map.jpg)

## Second study: sarcoptic mange in wild canids

The yaws audit showed that open primate images are too few. The second study asks whether a skin disease with abundant public photos can support screening at all. We built a matched set of 1,906 iNaturalist photos of coyote, red fox and gray fox in the US and Canada: 952 photos reported as mangy by observers and 954 research-grade controls matched 1:1 by species and country (1,435 observer logins).

- A probe on CLIP ViT-B/32 / BioCLIP v1 embeddings reached AUC 0.794 / 0.816 under observer-grouped cross-validation, with sensitivity at 95% control specificity of 0.380 / 0.428.
- Transfer held in a US-to-Canada hold-out (0.793 / 0.829) but fell to 0.649 when trained on project-submitted cases and tested on text-only cases.
- A metadata-only model with no pixels reached AUC 0.665; zero-shot prompts were weak (0.541 / 0.638).
- Applied to the 26 primate yaws-like panels, the mange probe flagged 34.6% (CLIP) / 50.0% (BioCLIP) at the 95% cut-off.
- The browser demo ([mangesitevercel.vercel.app](https://mangesitevercel.vercel.app/), source in [`mange/site/`](mange/site/)) runs a quantised CLIP encoder locally; its flag decisions agree with the reference encoder on 93.3% of study photos (Pearson r = 0.953). Labels are observer reports, not veterinary diagnoses, and controls are not confirmed healthy.

Read [`mange/README.md`](mange/README.md) and [`mange/mange_paper.pdf`](mange/mange_paper.pdf).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Rebuild the image sets (network needed; deterministic, seed 42)
python scripts/01_acquire_inat.py            # 1,500 iNaturalist photos -> data/field/images
python scripts/02_prepare_lesions.py         # 33 lesion panels      -> data/lesions/images
python scripts/00_fetch_map_data.py          # Natural Earth country outlines

# 2) Extract embeddings (CLIP + BioCLIP v1, CPU, ~5 min)
python scripts/03_extract_embeddings.py --model clip_vitb32 --cache work/hf_cache
python scripts/03_extract_embeddings.py --model bioclip_v1 --cache work/hf_cache

# 3) Metrics, heatmaps, spatial audit, figures, tables, assets, PDF
python scripts/04_run_experiments.py
python scripts/05_heatmaps.py
python scripts/06_spatial.py
python scripts/07_figures.py
python scripts/08_tables.py
python scripts/09_build_pdf.py               # writes paper/paper.pdf
python scripts/10_pack_repo_assets.py
```

Notes:

- Steps 04 and 06 run offline once steps 01–03 have produced their inputs. Step 07 also needs `data/external/ne_110m_admin_0_countries.geojson` (script 00).
- Script 05 needs the CLIP model download plus embeddings written by script 03.
- The analysis ran on CPU with Python 3.12, 4 cores, 8 GB RAM (no GPU). CLIP embedding took about 1 minute; BioCLIP v1 about 4 minutes. BioCLIP 2 was attempted under a 4 GB limit and was killed (exit 137); it is not included.

## Licences and credits

- **Code** (`scripts/`, `src/`): MIT Licence, see [`LICENSE`](LICENSE).
- **Third-party images and article text:** remain under their own licences. iNaturalist field photos keep their photo-level licences (many are non-commercial); lesion panels are CDC public domain or CC BY 4.0. Attribution strings, source URLs and licence URLs are in the metadata CSVs. The MIT licence does not relicense these images.
- **Natural Earth** country outlines: public domain.
- **Content note:** some panels come from openly published clinical figures and show genital, disfiguring or ulcerative lesions; one top-scoring iNaturalist field photo shows butchered carcasses. Filter `docs/assets/lesions/` or `docs/assets/` if this matters for your use.

## Citation

If you use this benchmark, audit or code, please cite the paper (see [`CITATION.cff`](CITATION.cff)) and the original lesion sources listed in Table 1 of the paper.

```bibtex
@misc{gumise2026yaws,
  author       = {Gumise, Zoe Faith},
  title        = {Looking for Yaws in the Open Image Commons: A Feasibility Benchmark and Confounding Audit for Vision-Language Screening of Primate Skin Lesions},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/Zoe4370/primate-skin-yaws-screening}
}
```

## Main references

1. Mubemba B, et al. (2020). *Emerging Infectious Diseases* 26(6):1283–1286. https://doi.org/10.3201/eid2606.191713
2. Goldberg TL, et al. (2025). *Emerging Infectious Diseases* 31(4):799–803. https://doi.org/10.3201/eid3104.241562
3. Chuma IS, et al. (2018). *Emerging Infectious Diseases* 24(6):1002–1009. https://doi.org/10.3201/eid2406.180037
4. Knauf S, et al. (2015). *PLOS ONE* 10(11):e0143100. https://doi.org/10.1371/journal.pone.0143100
5. Ramon M, et al. (2026). *EcoHealth*. https://doi.org/10.1007/s10393-026-01799-1
6. Labarrere et al. (2026). *iScience*. https://doi.org/10.1016/j.isci.2026.117214
7. Hockings KJ, et al. (2021). Leprosy in wild chimpanzees. *Nature* 598:652–656.
8. Murray KI, et al. (2026). Automating visual recognition of leprosy in wild chimpanzees. arXiv:2607.17395. https://doi.org/10.48550/arXiv.2607.17395
9. Barroso P, Palencia P (2025). *Journal of Applied Ecology* 62(11):2894–2913. https://doi.org/10.1111/1365-2664.70171
10. Radford A, et al. (2021). CLIP. ICML 2021. arXiv:2103.00020.
11. Stevens S, et al. (2024). BioCLIP. CVPR 2024. arXiv:2311.18803.
