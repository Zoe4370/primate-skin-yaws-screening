# Screening Wild Canids for Sarcoptic Mange from Public Photos: A Matched Benchmark, Transfer Tests, and a Browser Tool

**Zoe Faith Gumise**  
GitHub: [Zoe4370](https://github.com/Zoe4370). 20 December 2026.  
Code, metadata and figures: `mange/` folder of this repository. Browser demo: https://mangesitevercel.vercel.app/

Public iNaturalist photos can rank coyote and red fox photos by whether an observer reported sarcoptic mange with a cross-validated AUC of 0.79–0.82, and the score survives a US-to-Canada hold-out (0.79–0.83). It drops to 0.65 when the label source changes, metadata alone reaches 0.67, and the model flags 35–50% of primate yaws-like panels. The labels are observer reports, not veterinary diagnoses. The result is a useful screening benchmark and a working browser demo, not a diagnostic test.

## Abstract

The earlier feasibility audit in this repository showed that open images cannot yet support yaws-like screening in wild primates: 26 panels were found and strong scores were driven by photo style. A fair next question is whether a wildlife skin disease with abundant public photos can support screening at all. We built a matched dataset of **1,906 iNaturalist photos** of coyote (*Canis latrans*), red fox (*Vulpes vulpes*) and gray fox (*Urocyon cinereoargenteus*) in the United States and Canada: **952 photos reported as mangy** by observers (project membership or explicit text) and **954 research-grade controls** matched 1:1 by species and country, with 1,435 observer logins. Zero-shot CLIP prompts were weak (AUC 0.54–0.64). A logistic probe on CLIP ViT-B/32 or BioCLIP v1 image embeddings reached **AUC 0.794** (95% CI 0.770–0.816) and **0.816** (0.792–0.838) under observer-grouped 5-fold cross-validation, with sensitivity at 95% control specificity of **0.380** and **0.428**. Transfer was good across countries (train US, test Canada: 0.793 and 0.829) and weaker across label sources (train on project-submitted cases, test on text-only cases: **0.649** for both models). A metadata-only model with no pixels reached **AUC 0.665**, and within-state AUCs stayed between 0.67 and 0.95. Applied to the 33 primate panels from the yaws audit, the mange probe flagged 34.6% (CLIP) and 50.0% (BioCLIP) of yaws-like panels and 42.9% and 14.3% of leprosy-like panels at the 95% cut-off. An informal non-expert review of four 24-image contact sheets found label noise on both classes. We release the dataset metadata, code, results, and a browser tool that runs a quantised CLIP encoder locally; the tool is calibrated to the study controls and states its limits on the same page.

## 1. Introduction

The yaws audit in this repository ended with a negative result: only 26 yaws-like panels from 18 animals and 6 papers were available from open sources, below the pre-set 50–100-image feasibility threshold, and its apparent high scores were inflated by publication style and by leprosy confusers. That leaves a practical question: is the problem specific to yaws and primates, or does screening from public photos fail for wildlife skin disease in general?

Sarcoptic mange, caused by the mite *Sarcoptes scabiei*, is a common and visually striking skin disease of wild canids. It produces hair loss, crusting, and thin body condition. Public photos of coyotes and foxes are abundant on iNaturalist, and many observers explicitly say when an animal has mange. Unlike the yaws audit, the positive and control photos can come from the **same platform, the same species, and the same countries**, which removes the biggest style gap in the earlier study. It also allows a real test of geographic and label-source transfer.

Four questions guide the analysis. Can a vision-language model separate observer-reported mange photos from matched control photos of the same species? Does the score hold when the model is tested in a new country, or trained on a different kind of label? How much of the signal is available from metadata without looking at pixels at all? Can the validated probe be shipped as a small tool that a person can actually use, with its limits in view?

The answer to the first is a qualified yes. The answers to the other three are more mixed, and together they define the contribution: a benchmark that separates a real but noisy signal from photography and geography confounds, and a calibrated demo that does not overclaim.

## 2. Data

### 2.1 Acquisition

We queried the iNaturalist observations API on 20 December 2026 for three canid species in the United States (place 1) and Canada (place 6712). All photos were restricted to licences that allow reuse with attribution: CC0, CC BY, CC BY-NC, CC BY-SA or CC BY-NC-SA. One photo (the first allowed one) was kept per observation. Images were resized to at most 448 px on the long side.

The positive class contains 952 reported-mange photos. An observation entered it if it met at least one of two rules within the target species and countries:

1. it belongs to iNaturalist project 205334, *North American Fox Mange Project* (303 observations in total); or
2. its description, tags or species guess contains a whole-word mange term (`mange`, `mangey`, `sarcoptic*`, `scabies`, `scabetic`), found through iNaturalist full-text search.

After licence, location and image-quality filtering, 952 photos were kept. The label evidence is: text only 728, project only 160, both 64. The positives include 938 research-grade, 8 needs-ID and 6 casual observations. None is confirmed by a veterinary examination or a laboratory test.

Controls are 954 research-grade photos of the same three species in the same two countries, under the same licence rules, with no mange-like or disease word in the description or tags, and not in three wildlife-disease projects (205334, 23755, 76651). They were sampled deterministically (seed 42) to the same species × country counts as the positives. Controls are not confirmed healthy.

### 2.2 Composition and matching

| Group | Reported mange | Controls |
|:---|---:|---:|
| Photos | 952 | 954 |
| Coyote (*Canis latrans*) | 428 | 428 |
| Red fox (*Vulpes vulpes*) | 516 | 518 |
| Gray fox (*Urocyon cinereoargenteus*) | 8 | 8 |
| United States | 832 | 834 |
| Canada | 120 | 120 |
| Observer logins (all photos) | 1,435 unique | — |
| Research-grade photos | 938 | 954 |

Licence counts: reported mange CC BY-NC 822, CC BY 90, CC0 23, CC BY-SA 11, CC BY-NC-SA 6; controls CC BY-NC 834, CC BY 59, CC0 34, CC BY-NC-SA 20, CC BY-SA 7. Observation years span 1992–2026. Each photo is one observation, and most observers contribute only a few photos; we group by observer login in all cross-validation.

![Dataset overview](figures/fig1_dataset.png)

*Figure 1. The matched dataset. Species, country and photo licences by class; the positive label comes either from project membership, from an explicit text mention, or both; reported-mange photos are more common in recent years.*

## 3. Methods

### 3.1 Encoders and prompts

We used two frozen image encoders: **CLIP ViT-B/32** (OpenAI weights through `open_clip`) and **BioCLIP v1** (ViT-B/16, `hf-hub:imageomics/bioclip`). Every photo was embedded once and L2-normalised. For zero-shot scoring we fixed six mange prompts ("a photo of a coyote or fox with sarcoptic mange", "…patchy hair loss", "…crusty, thickened skin", "…severe skin disease", "…infected skin lesion and fur loss", "a scabby, hairless wild canid") and six control prompts ("a healthy coyote or fox with full fur", "normal skin and a thick coat", "a healthy fox or coyote in the wild", "intact, unbroken skin", "a normal, healthy animal", "no skin disease"). The zero-shot score is the mean cosine similarity to the mange prompts minus the mean cosine similarity to the control prompts. All 36 prompt pairs were also evaluated.

### 3.2 Probe and thresholds

The main score is a logistic regression (C = 1, balanced class weights) on the L2-normalised image embedding. We used observer-grouped 5-fold cross-validation: all photos from a given observer login stay in one fold, so a photographer cannot be in both training and test sets. The primary threshold is the 95th percentile of control out-of-fold scores (95% specificity on the control proxy). Sensitivity at that threshold, AUC and average precision are reported with 95% confidence intervals from a cluster bootstrap over observers (2,000 resamples). A final probe trained on all photos is used only for the browser tool and the cross-disease check; its full-data scores are descriptive.

### 3.3 Transfer and confound tests

We ran five extra checks.

- Geography hold-out. Train on all US photos, test on all Canadian photos; and the reverse.
- Label-source hold-out. Train on positives that are in the mange project, test on text-only positives (and the reverse), using a 50/50 observer split of controls for train and test.
- Research-grade only. Repeat observer-grouped CV after dropping the 14 non-research-grade positives.
- Metadata-only baseline. A logistic regression on species, country, top-12 state, quality grade, month, log photo count and coordinate presence, with no pixels, evaluated with the same observer-grouped CV.
- Cross-disease check. The final probe was applied to the 26 yaws-like and 7 leprosy-like primate panels from the original audit, using the same 95% control threshold.

We also checked whether the probe tracks a simple **photo-style axis** (close-up skin vs wide habitat photo) on controls, and computed within-state AUCs for states with at least 15 photos per class.

### 3.4 Informal visual review

One non-expert reviewer (the analyst) looked at four contact sheets of 24 thumbnails each: random reported-mange photos, the reported-mange photos with the lowest scores, the controls with the highest scores, and random controls. This is a quick sanity check, not a validation study, and no veterinarian took part.

### 3.5 Browser tool

The demo applies the CLIP probe in the browser. The CLIP ViT-B/32 vision encoder is loaded from the Hugging Face `Xenova/clip-vit-base-patch32` ONNX repository in 8-bit quantised form through `transformers.js`, and the probe weights (512 numbers and one intercept) are stored in `mange/site/model.json`. The photo never leaves the device. The quantised encoder was calibrated on all 1,906 study photos: its scores correlate with the open_clip reference at Pearson r = 0.953 and Spearman ρ = 0.951, and the two encoders agree on 93.3% of flag decisions. The demo's flag threshold is the 95th percentile of the quantised encoder's control scores (0.331). The 93.3% figure comes from running the ONNX encoder in Python; the live page adds its own image-resizing step. To close that gap, the same page pipeline was run over all 1,906 study photos in a Chromium browser, using transformers.js 3.7.5 and the same processor call as the page: the browser scores correlated with the Python ONNX scores at Pearson r = 0.985 and Spearman ρ = 0.984, flag decisions agreed on 1,831 of 1,906 photos (96.1%), and the browser scores gave an AUC of 0.826 against the observer-reported labels (Python ONNX: 0.829). In a further spot check of the deployed page on 9 photos, 8 of 9 flag decisions matched the Python ONNX run; the 6 photos far from the cut-off stayed on the same side of the line and differed by less than 0.2 score units, while the 3 near the cut-off differed by 0.12–0.36 (one control scored 0.26 in Python, below the line, and 0.62 in the browser, above it). Per-photo browser scores are in `mange/results/browser_per_image_scores.csv` and the summary is in `mange/results/browser_run_summary.json`.

## 4. Results

### 4.1 Main performance

| Score | CLIP ViT-B/32 | BioCLIP v1 |
|:---|---:|---:|
| Zero-shot ensemble AUC | 0.541 [0.511, 0.569] | 0.638 [0.608, 0.665] |
| Zero-shot sensitivity at 95% control specificity | 0.083 | 0.141 |
| Prompt-pair AUC range (36 pairs) | 0.459–0.551 | 0.426–0.669 |
| **Probe, observer-grouped CV AUC** | **0.794 [0.770, 0.816]** | **0.816 [0.792, 0.838]** |
| Probe sensitivity at 95% control specificity | 0.380 | 0.428 |
| Probe AUC, train US → test Canada (n = 120/120) | 0.793 | 0.829 |
| Probe AUC, train Canada → US (n = 832/834) | 0.734 | 0.749 |
| Probe AUC, train project → test text-only | 0.649 | 0.649 |
| Probe AUC, train text-only → test project | 0.774 | 0.757 |
| Probe AUC, research-grade positives only | 0.792 | 0.817 |
| **Metadata only, no pixels (AUC)** | **0.665 [0.637, 0.694]** | same |
| Metadata-only sensitivity at 95% specificity | 0.190 | same |

Probe AUC per observer-grouped fold was 0.763–0.827 for CLIP and 0.796–0.846 for BioCLIP. Zero-shot prompts did not work well: CLIP's best single prompt pair barely reached chance. Figure 2 shows the score distributions; Figure 3 shows ROC curves for the probe, zero-shot and metadata-only models.

![Score distributions](figures/fig2_scores.png)

*Figure 2. Out-of-fold probe scores for reported-mange photos and controls. The dashed line is the 95% control cut-off.*

![ROC curves](figures/fig3_roc.png)

*Figure 3. ROC curves. The probe is clearly better than zero-shot CLIP, but the metadata-only model is well above the diagonal.*

### 4.2 Transfer is good across countries, weak across label sources

The US→Canada hold-out barely changed the AUC (0.79–0.83). The reverse direction, training on the smaller Canadian set and testing on the much larger US set, dropped slightly (0.73–0.75). The weak point is the **label source**. A model trained only on project-submitted cases (where an observer went to the trouble of adding the observation to a mange project) transferred poorly to text-only cases: AUC 0.649 for both encoders, and sensitivity at 95% specificity fell to 0.15 for CLIP and 0.14 for BioCLIP. The reverse direction (train on text-only, test on project cases) was stronger, 0.77–0.76. The two positive subsets differ in how the photos were taken and how severe the animals look, and the model learns part of that difference.

![Validation protocols](figures/fig4_validation.png)

*Figure 4. AUC by validation protocol. Error bars are omitted here; 95% bootstrap intervals are in `mange/results/metrics_probes.csv`.*

### 4.3 Confounders: metadata, geography, photo style, and other diseases

The metadata-only baseline reached AUC 0.665 without seeing any pixels. Its strongest coefficient was the number of photos in the observation (reported-mange observations have more photos on average), followed by month and state. Quality grade alone had AUC 0.493. Within states that had at least 15 photos per class, the probe still separated the classes: CLIP 0.74–0.79 and BioCLIP 0.67–0.95 (Figure 5, left). So geography is not the whole story, but a model that only looks at metadata is already well above chance.

On the original primate panels, the mange probe scored 26 yaws-like panels with AUC 0.851 (CLIP) and 0.893 (BioCLIP) against the canid controls, and flagged 34.6% / 50.0% of them at the 95% cut-off. It flagged 3/7 leprosy-like panels (42.9%) with CLIP and 1/7 (14.3%) with BioCLIP. These panels are a different species, a different disease and a different photo style, so the result is not a fair test of canid screening; it is a warning that a "lesion detector" built on one disease will fire on another.

![Transfer and confounders](figures/fig5_transfer_and_confounders.png)

*Figure 5. Left: within-state AUC for states with at least 15 photos per class ("blank/other" = records without a parsed state code). Right: flags on primate panels from the yaws audit at the 95% canid-control cut-off.*

### 4.4 Informal visual review

Four hundred and fifty-six thumbnails would be needed for a real review; we looked at 96 in four sheets, and the findings are simple:

- **Random reported-mange photos (24).** About 8 showed a thin or patchy coat, bare patches, or a thin tail compatible with mange. Four showed no clearly visible canid (blurred vegetation, dark frames, or a photo of a camera screen). The rest looked normal or were too small to judge.
- **Highest-scoring controls (24).** At least 3–4 showed thin or patchy coats that could be mild mange. Some "false positives" are likely label noise in the control class.
- **Lowest-scoring reported-mange photos (24).** Several were empty camera-trap frames, dark or distant shots, or photos of animals in snow. Others were clear-looking mangy foxes that the model simply scored low. Misses come from both label noise and hard images.
- **Random controls (24).** Mostly ordinary-looking coyotes and foxes, consistent with a mostly healthy control group, with occasional ambiguous animals.

These observations are not expert judgements and do not change any label. They do show that both classes contain errors, which caps how high any model can score and how far the 0.79–0.82 AUC should be trusted.

## 5. The browser tool

The live demo is the `mange/site/` folder. It has a single page: choose or drop a photo, press "Score this photo", and the page loads the quantised CLIP encoder (about 90 MB on the first use), computes the probe score locally, and shows:

- the raw score on the same scale as the study;
- whether it is above the 95% control cut-off (0.331 for the quantised encoder);
- the logistic value, labelled as a ranking aid and not a probability;
- a short summary of the cross-validation numbers, the metadata baseline, the label-source drop and the cross-disease flags;
- the limits: observer labels, species and photo type, whole-image cues, false positives and misses, no diagnosis.

Four example photos from the study are included under CC0 or CC BY with attribution (the two highest-scoring reported-mange photos and the two lowest-scoring controls under those licences; they are chosen to show both outcomes clearly, not as a random sample). All other photos stay on the user's device. In a browser run over the 1,906 study photos the quantised encoder's full-data AUC was 0.826, with sensitivity 0.434 at the 95% threshold; those numbers are descriptive because the probe was trained on all photos, and the honest numbers remain the observer-grouped CV values. The tool is a research prototype, not a veterinary product.

## 6. Limitations

1. **No confirmed labels.** The 952 positives are observer reports and the 954 controls are unlabelled research-grade photos. Neither class was checked by a veterinarian or by pathogen testing. The visual review suggests both classes contain errors.
2. **Metadata and photography confounds.** Species and country are matched, but positives are richer in project submissions, multi-photo observations, certain states and certain months. Metadata alone reaches AUC 0.665. Within-state checks are reassuring but based on 6 groups with at least 15 photos per class.
3. **Label-source dependence.** The project-to-text transfer AUC of 0.649 is the clearest warning: the model partly learns how project cases look, not only the disease.
4. **Different photo styles.** Even on one platform, people photograph a mangy animal differently from a healthy one (closer, in yards, in winter, with more frames). The style audit on controls was weak (Spearman −0.18 to 0.28), so style is not the whole signal, but it is not eliminated.
5. **Cross-disease flags.** The probe flags a substantial share of primate yaws-like panels, which is expected for a lesion model but rules out using this probe as a general "sick animal" detector.
6. **Tool encoder.** The browser uses a quantised encoder. In a Python run its scores correlate r = 0.95 with the reference encoder and flag decisions agree 93.3% of the time. Run over all 1,906 photos in a browser, the same page pipeline correlated r = 0.985 with the Python ONNX run and agreed on 96.1% of flags, with a full-data AUC of 0.826. On 9 spot-checked photos, 8 of 9 flags matched the Python ONNX run and near-threshold scores differed by up to 0.36. It is not identical to the Python pipeline.
7. **Small subgroups.** Gray fox has 8 photos per class, and Canada has 120 per class; subgroup estimates are unstable.
8. **No outbreak-level external validation.** We did not have access to agency outbreak maps or clinic records. Our "external" checks are geography and label-source hold-outs, not independent ground truth.
9. **One non-expert reviewer.** All visual checks are informal and by a single non-expert.

## 7. Further work

1. **Expert-labelled subset.** Have a wildlife veterinarian score a stratified subset (for example 150 positives and 150 controls) blind, with two reviewers and a reported Cohen's kappa. This would turn the observer label into a validated one and would measure the label noise directly.
2. **Independent ground truth.** Partner with a wildlife rehabilitation clinic, wildlife agency or camera-trap project for confirmed cases (veterinary diagnosis, skin scraping or PCR for *Sarcoptes scabiei*) and link them to photos.
3. **Prospective use.** Test the tool on new photos as they arrive, or on camera-trap images, without refitting.
4. **Photo-style control inside the same platform.** Balance positives and controls by photo distance, season, urban/rural setting and number of photos, or match on those variables.
5. **Other diseases.** Repeat the pipeline on avian pox or house finch eye disease to see whether the "public images give moderate AUC but confounded labels" pattern holds.


## 8. Reproducibility and data notes

The pipeline is in `mange/pipeline/`:

1. `01_acquire_mange.py` rebuilds the 1,906-photo dataset from the iNaturalist API (seed 42; photos not stored in the repository; metadata with observer, licence, attribution and URLs is stored in `mange/data/mange_metadata.csv`).
2. `02_extract_embeddings.py --model clip_vitb32` and `--model bioclip_v1` rebuild embeddings on CPU (about 1 and 4 minutes).
3. `03_run_experiments.py` rebuilds all metrics, per-image scores, tool weights, review sheets and the `review/` CSV lists (contact-sheet JPEGs are produced locally and are not committed because they include many non-commercial and share-alike photos).
4. `04_export_tool.py` runs the quantised ONNX encoder over all study photos, sets the tool thresholds and exports `mange/site/model.json` and four CC0/CC BY sample images. The same page pipeline was run over all 1,906 photos in a browser; its scores are in `mange/results/browser_per_image_scores.csv`.
5. `05_figures.py` rebuilds the figures, the within-state table and `mange/results/tables.md`.
6. `06_build_pdf.py` builds this paper as `mange/mange_paper.pdf`.

The data are iNaturalist photos; each row in `mange_metadata.csv` keeps the observation ID, photo ID, photographer login, licence, attribution string, and links to the observation and photo page. Photos remain under their own licences. Code is MIT licensed, like the rest of this repository.

## References

1. Pence DB, Ueckermann E (2002). Sarcoptic mange in wildlife. *Revue Scientifique et Technique (International Office of Epizootics)* 21(2):385–398.
2. Barroso P, Palencia P (2025). *Journal of Applied Ecology* 62(11):2894–2913. https://doi.org/10.1111/1365-2664.70171
3. Radford A, et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML 2021*. arXiv:2103.00020.
4. Stevens S, et al. (2024). BioCLIP: a vision foundation model for the tree of life. *CVPR 2024*. arXiv:2311.18803.
5. iNaturalist Open Data and Observations API. California Academy of Sciences. Accessed 20 December 2026. https://api.inaturalist.org/v1/docs/
6. Gumise ZF (2026). Looking for Yaws in the Open Image Commons: A Feasibility Benchmark and Confounding Audit for Vision-Language Screening of Primate Skin Lesions. GitHub repository. https://github.com/Zoe4370/primate-skin-yaws-screening
