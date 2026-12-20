# Sarcoptic mange screening from public photos

This folder is the second study in this repository. It follows the negative result of the
yaws audit with a disease where public photos are abundant: **sarcoptic mange in coyotes, red
foxes and gray foxes**. The full write-up is [`mange_paper.md`](mange_paper.md) and its PDF is
[`mange_paper.pdf`](mange_paper.pdf). The browser demo is live at
https://mangesitevercel.vercel.app/ (source in [`site/`](site/)).

> **Takeaway.** A probe on CLIP/BioCLIP image embeddings separates observer-reported mange
> photos from matched controls with AUC **0.79–0.82** under observer-grouped cross-validation
> (sensitivity **0.38–0.43** at 95% control specificity). It holds in a US-to-Canada hold-out
> (AUC **0.79–0.83**) but falls to **0.65** when trained on project-submitted cases and tested on
> text-only cases. Metadata alone reaches **AUC 0.665**, and the probe flags **35–50%** of the
> primate yaws-like panels. Labels are observer reports, not veterinary diagnoses; controls are
> not confirmed healthy.

## Files

| Path | Contents |
|:---|:---|
| [`mange_paper.md`](mange_paper.md) / [`mange_paper.pdf`](mange_paper.pdf) | Paper (9 pages) |
| [`figures/`](figures) | 5 figures |
| [`data/mange_metadata.csv`](data/mange_metadata.csv) | 1,906 photos: 952 reported-mange + 954 matched controls. Columns include observation ID, photo ID, label, label evidence, species, country, state, coordinates, date, observer, quality grade, licence, attribution, observation and photo URLs, description excerpt |
| [`data/acquisition_summary.json`](data/acquisition_summary.json) | Counts, rules, query notes |
| [`results/`](results) | `validation_summary.json`, `metrics_zero_shot.csv`, `metrics_probes.csv`, `prompt_sensitivity.csv`, `per_image_scores.csv`, `within_state.csv`, `onnx_per_image_scores.csv`, `browser_per_image_scores.csv`, `browser_run_summary.json`, `tool_model_clip_vitb32.json`, `tool_export.json`, `tables.md`, and `review/*.csv` (IDs and scores for the visual check; the contact-sheet JPEGs are rebuilt locally and are not committed because they include non-commercial and share-alike photos) |
| [`pipeline/`](pipeline) | Steps 01–06: acquire → embed → evaluate → export tool → figures → PDF |
| [`site/`](site) | Static browser demo: `index.html`, `app.js`, `styles.css`, `model.json` (probe weights, thresholds, metrics), `samples.json` and 4 CC0/CC BY example photos |

## Dataset at a glance

| | Reported mange | Controls |
|:---|---:|---:|
| Photos | 952 | 954 |
| Coyote / red fox / gray fox | 428 / 516 / 8 | 428 / 518 / 8 |
| US / Canada | 832 / 120 | 834 / 120 |
| Label evidence | text only 728, project only 160, both 64 | research-grade, no disease word |
| Quality grade | 938 research, 8 needs-ID, 6 casual | 954 research |
| Observers | 1,435 unique logins across both classes | — |

Photos are not stored in the repository; `mange_metadata.csv` has the IDs, licences, credits and
links so each photo can be traced on iNaturalist. The four site example photos (CC0 / CC BY) are
included with attribution.

## Results (see `results/validation_summary.json`)

| Protocol | CLIP ViT-B/32 AUC | BioCLIP v1 AUC |
|:---|---:|---:|
| Probe, observer-grouped 5-fold CV | 0.794 [0.770, 0.816] | 0.816 [0.792, 0.838] |
| Probe sensitivity at 95% control specificity | 0.380 | 0.428 |
| Train US → test Canada | 0.793 | 0.829 |
| Train Canada → US | 0.734 | 0.749 |
| Train project cases → test text-only cases | 0.649 | 0.649 |
| Train text-only → test project cases | 0.774 | 0.757 |
| Research-grade positives only | 0.792 | 0.817 |
| Zero-shot ensemble | 0.541 [0.511, 0.569] | 0.638 [0.608, 0.665] |
| Metadata only, no pixels | 0.665 [0.637, 0.694] | same |

- Cross-disease flags at the 95% cut-off: yaws-like panels 26: 34.6% (CLIP) / 50.0% (BioCLIP);
  leprosy-like panels 7: 42.9% / 14.3%.
- Within-state AUC (states with at least 15 photos per class): CLIP 0.74–0.79; BioCLIP 0.67–0.95.
- Browser encoder (Xenova CLIP ViT-B/32 ONNX q8): Pearson r = 0.953 with the reference encoder,
  93.3% flag agreement; full-data descriptive AUC 0.829, sensitivity 0.444 at its own 95% cut-off
  (threshold 0.331).

## Reproduce

```bash
# 1) Rebuild metadata and images (network needed; deterministic, seed 42)
python mange/pipeline/01_acquire_mange.py

# 2) Extract embeddings (CPU, about 1 min CLIP and 4 min BioCLIP)
python mange/pipeline/02_extract_embeddings.py --model clip_vitb32
python mange/pipeline/02_extract_embeddings.py --model bioclip_v1

# 3) Metrics, probe weights and review sheets
python mange/pipeline/03_run_experiments.py

# 4) Browser-tool calibration and site export (needs work/xenova_clip/vision_model_quantized.onnx;
#    download from https://huggingface.co/Xenova/clip-vit-base-patch32 onnx/vision_model_quantized.onnx)
python mange/pipeline/04_export_tool.py

# 5) Figures and tables; 6) PDF
python mange/pipeline/05_figures.py
python mange/pipeline/06_build_pdf.py
```

Notes: `03` reads the original yaws/leprosy embeddings from `data/embeddings/` for the
cross-disease check. `04` uses `onnxruntime` (CPU) to run the same quantised model that the
browser loads. To serve the demo locally: `python -m http.server 8000 --directory mange/site`.

## Licences and credits

- Code in this folder: MIT Licence, like the rest of the repository.
- iNaturalist photos remain under their photo-level licences (CC0, CC BY, CC BY-NC, CC BY-SA,
  CC BY-NC-SA); attribution strings and licence URLs are in `mange_metadata.csv`. The MIT licence
  does not relicense these photos.
- CLIP ViT-B/32 weights from OpenAI; BioCLIP v1 from the Imageomics Institute; the browser
  encoder from the Xenova/clip-vit-base-patch32 ONNX export on Hugging Face.
- **Content note.** Some photos show thin, injured or dead animals; some visual-review sheets
  (rebuilt locally) include dead animals. Some panels in the yaws study show genital and orofacial
  lesions.

## Limits (short form)

Observer-reported labels only; no veterinary exam or pathogen test; controls not confirmed
healthy; metadata and photo-count confounds (metadata-only AUC 0.665); label-source drop to 0.649;
cross-disease flags on primate panels; browser encoder quantised; small Canadian and gray-fox
subgroups; no outbreak-level external validation; one non-expert reviewer for visual checks.
