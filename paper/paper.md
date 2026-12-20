# Looking for Yaws in the Open Image Commons

### A feasibility benchmark and confounding audit for vision-language screening of primate skin lesions

**Zoe Faith Gumise**  
GitHub: [Zoe4370](https://github.com/Zoe4370). Data snapshot and analysis: 19 December 2026.  
Code, data and figures: [github.com/Zoe4370/primate-skin-yaws-screening](https://github.com/Zoe4370/primate-skin-yaws-screening).

---

## Plain-language summary

This study asked whether free, public photographs on the internet are enough to build and test a computer tool that screens wild primates for yaws-like skin lesions. Before scoring any image we set a rule: if fewer than 50–100 distinct positive images could be found, we would not train a detector or claim diagnostic performance, and would instead report what the images can and cannot support.

After searching iNaturalist, Wikimedia Commons and open-access papers we found 26 yaws-like panels from 18 animals, 7 species and 5 countries, in 6 papers. That is below the target. We therefore built a small documented benchmark: the 26 panels, 7 leprosy panels as a confuser set, and 1,500 iNaturalist photos as a background comparison set.

CLIP and BioCLIP could often separate the paper panels from the iNaturalist photos. At the same threshold, however, they flagged 71–100% of the leprosy panels as lesion-positive, and a classifier trained only to recognise the photo style "paper figure versus iNaturalist photograph", with no lesion label at all, flagged 88% (CLIP) and 23% (BioCLIP) of the yaws panels. High scores therefore do not show that the models recognise yaws; they mostly show that the models recognise the kind of photo. Open image collections are not yet good enough for yaws screening in wild primates. The paper ends with the steps that would be needed to build a dataset that is.

---

## Abstract

Yaws-like treponemal skin disease has been described in wild non-human primates across Africa, but confirmed images are rare, scattered across papers, and collected with different cameras and purposes. Vision-language models such as CLIP can score images against free-text prompts without task-specific training, which makes them an attractive first step for wildlife health screening and also makes their scores easy to over-interpret. This paper asks a data-first question: can public online images support a credible visual screening benchmark for yaws-like lesions in wild primates?

We set a feasibility criterion of 50–100 distinct positive images in advance. Using open-access papers and licence-filtered searches of iNaturalist and Wikimedia Commons, we assembled 26 yaws-like panels from 18 individuals, 7 species, 5 countries and 6 papers (15 camera-trap frames, 5 field photographs, 3 video stills, 2 clinical photographs and 1 necropsy photograph), together with 7 leprosy panels from 3 chimpanzees as an external confuser set and 1,500 research-grade iNaturalist photos from 14 species, 11 countries and 769 observers as an unlabelled field background set. Because the positive set falls below target, we report a feasibility benchmark and negative-result audit rather than a diagnostic model.

Zero-shot CLIP ViT-B/32 with a pre-specified six-prompt ensemble reached a ROC-AUC of 0.968 (cluster-bootstrap 95% CI 0.939–0.991) for separating yaws-like panels from 746 held-out field images, with a sensitivity of 0.846 at 95% field specificity. This headline figure hides large prompt sensitivity (single prompt pair AUC 0.719; range over 36 prompt pairs 0.523–0.971) and near-complete cross-disease confusion: the same ensemble flagged 100% of leprosy panels at the same threshold. BioCLIP v1 was weaker (ensemble AUC 0.738, 95% CI 0.642–0.819; sensitivity 0.192 at 95% specificity). Logistic-regression probes trained on image embeddings reached AUC 0.982 (CLIP) and 0.895 (BioCLIP) under leave-one-individual-out validation, but flagged 85.7% and 71.4% of leprosy panels at 95% field specificity. A panel-versus-field *style* classifier that used no lesion labels reached AUC 1.000 (CLIP) and 0.992 (BioCLIP) and flagged 100% and 92.3% of yaws panels. A control probe trained only on leprosy versus field images flagged 88.5% of yaws panels (CLIP; AUC 0.973) and 23.1% (BioCLIP).

An audit of the 10 top-ranked field images found close-up portraits and camera-trap frames, and one photograph of butchered carcasses, but no clear open lesion. Spatially, 23.4% of field images lay within 50 km of a published panel site, and 22.5% had only country- or region-level coordinates. We conclude that opportunistic public images cannot yet support yaws-like screening claims for wild primates, and we release the benchmark, the code and this audit so that future work can measure what is real.

**Keywords:** yaws-like lesions; treponematosis; non-human primates; vision-language models; CLIP; BioCLIP; dataset audit; shortcut learning; wildlife health surveillance; open data.

---

## 1. Introduction

Yaws is a chronic skin disease caused by *Treponema pallidum* subspecies *pertenue*. Related treponemal infections cause similar skin and bone signs in wild non-human primates. Since the 1960s, yaws-like disease has been reported in baboons and monkeys in East and West Africa, and camera traps and field teams have recently documented suspect cases in chimpanzees, baboons, colobus and other species [1–6]. These reports matter for animal health and for public health, because some non-human primate treponematoses sit close to human yaws in the same ecosystems [8, 9].

Two practical gaps follow. First, cases are found by chance. A field team or a camera trap sees a lesion, a clinician or a primatologist describes it, and the observation reaches the literature years later. Second, most images that could help are locked in papers as multi-panel figures, or sit unlabelled in photo-sharing archives. No open, curated benchmark exists for yaws-like lesions in wild primates. Automated wildlife-health tools in general are early: a 2025 review of camera-trap studies of wildlife health found 35 studies, of which only one used artificial intelligence, and its evidence table lists yaws as not yet identified by camera traps [10].

Vision-language models (VLMs) such as CLIP [12] can compare an image with a text prompt, with no training on the target task. BioCLIP [13] is a CLIP-style model pre-trained on millions of images from the tree of life, so it might better represent animal appearance. A tempting pipeline is therefore simple: write the prompt “a photo of a primate with a yaws-like skin lesion”, score thousands of public photos, and review the top hits. If that worked, a conservation team could triage camera-trap footage tomorrow. If it only looks like it works, the field could waste years on false confidence.

### Feasibility criterion

Before any image was scored, we fixed a feasibility rule: a credible benchmark needs at least 50–100 distinct positive images from more than one individual and from more than one source. If the open image commons could not supply that, we would not train a detector or claim diagnostic performance. Instead we would report what could and could not be found, publish the small benchmark we do have with full provenance and licences, test whether strong-looking scores survive controls for photo source, prompt choice and disease confusion, and describe what a fit-for-purpose dataset would require.

The rest of the paper reports what happened.

### Summary of contributions

The work contributes a documented, licence-clean benchmark of 26 yaws-like panels from 18 individuals in 6 open-access sources, with a 7-panel leprosy confuser set and a 1,500-photo iNaturalist field background set. It adds an evaluation of zero-shot and few-shot use with pre-specified prompts, field splits grouped by observer, leave-one-individual-out and leave-one-source-out validation, and cluster-bootstrap confidence intervals. It also adds a set of confounding audits: prompt-pair sensitivity, a source-style classifier, a leprosy-trained control probe, a style-matched field subset, and an audit of spatial coverage. The overall result is negative: the benchmark is too small, too clustered and too confounded to support a screening claim, and the audits identify the mechanisms that produce misleadingly high scores.

---

## 2. Related work

Published reports of yaws-like disease in wild primates include of yaws-like lesions in chimpanzees in Guinea [1], olive baboons, chimpanzees, L'Hoest's monkeys and red colobus in Kibale National Park, Uganda [2], olive baboons at Lake Manyara and Tarangire in Tanzania [3], a green monkey in Niokolo-Koba, Senegal [4], chimpanzees in Dindefelo, Senegal [6], and Guinea baboons in Cantanhez National Park, Guinea-Bissau [5]. Lesion appearance ranges from crusting and papules to destructive facial ulcers, limb ulcers and genital lesions. The original authors describe these as “yaws-like” or “consistent with treponemal infection”; none of the photo panels alone confirms the pathogen.

Leprosy (*Mycobacterium leprae*) in wild chimpanzees produces nodules, depigmentation, disfigurement and ulcers that can resemble severe treponemal disease [7]. A screening tool that cannot tell leprosy-like from yaws-like skin disease still has some value for “abnormal skin” triage, but it cannot be sold as yaws-specific. We use the 7 published leprosy panels from Hockings *et al.* [7] as an external confuser set.

To our knowledge, the only published deep-learning system for leprosy in wild great apes is a 2026 arXiv preprint by Murray *et al.* [11]. It used 303 videos (71,508 frames, 125,670 crops) from 48 cameras in Cantanhez National Park to detect leprosy-like signs in chimpanzees, and reported track-level balanced accuracy of 0.941 for its best configuration. That work shows what is possible when a study collects purpose-built video with expert labels. Our question is the complementary one: what can be done with the images that already exist online?

Neural models readily learn superficial cues that correlate with labels in the training data, such as background, framing or camera type, rather than the intended pathology [14]. Publication figures differ from citizen-science photos in crop, scale, lighting, text overlays and body region. A model that separates “paper panels” from “field photos” will score well on any test that keeps that difference, even if it knows nothing about lesions. We therefore measure how much of the apparent performance can be reproduced by source-only and wrong-disease controls.

---

## 3. Data audit and feasibility

### 3.1 What we searched

For iNaturalist we queried the iNaturalist observations API [15] on 19 December 2026 for 14 primate taxa across 11 African countries where yaws-like disease has been reported or is plausible (Table S1 in `results/descriptive_stats.json`). Only research-grade observations with at least one photo under CC0, CC BY, CC BY-NC, CC BY-SA or CC BY-NC-SA were eligible. Keyword searches for “yaws”, “yaws baboon”, “skin lesion primate”, “ulcer baboon”, “lesion chimpanzee” and “yaws chimpanzee” returned **no relevant primate observations**. The field photos are therefore a background sample, not a set of known negatives.

Searches of Wikimedia Commons for yaws-like lesions in primates returned no usable images. We did not harvest Flickr: no API key was available, and a curated harvest without one was out of scope for this snapshot. One news-agency photo of a sooty mangabey was excluded because its page said “Licensed content”.

From open-access papers we extracted individual panels from figures and supplementary files where the licence allowed reuse with attribution: CDC *Emerging Infectious Diseases* (public domain), *PLOS ONE* (CC BY 4.0), *iScience* (CC BY 4.0), *EcoHealth* (CC BY 4.0) and *Nature* (CC BY 4.0). Cropping from the multi-panel figure is the only edit. Table 1 lists every source.

### 3.2 Feasibility outcome: 26 positives, below target

We found 26 yaws-like panels showing 18 individuals across 7 species, 5 countries and 6 papers (Fig. 1). By photo type they are 15 camera-trap frames, 5 field photographs, 3 video stills, 2 clinical photographs and 1 necropsy photograph. Thirteen of the 26 panels come from one paper (Ramon *et al.* [5], main and supplementary figures) and describe 7 Guinea baboons from one national park. Half of the positive set therefore comes from a single outbreak cluster in one species at one site.

![Figure 1. Feasibility of yaws-like lesion images in open sources.](figures/fig1_feasibility.jpg)

**Figure 1.** *(A)* Yaws-like panels found per source. The dashed line marks the lower bound of the pre-set target (50–100 distinct positive images). *(B)* Counts of yaws-like panels, individuals and papers, next to the leprosy confuser set.

The leprosy confuser set adds 7 panels of 3 chimpanzees from Hockings *et al.* [7], from Cantanhez (Guinea-Bissau) and Taï (Côte d'Ivoire). Together, the lesion benchmark has 33 panels, 21 individuals and 8 source figures.

**Table 1.** Published lesion panels in the benchmark. Panels are crops from the cited open-access figures; no other edits were made. Licences: CDC EID public domain; CC BY 4.0 for all others. Full credits and URLs are in `data/lesions/lesion_metadata.csv`.

| Source | Label | Species (panels) | Site(s) | Setting | Panels | Individuals |
|:---|:---|:---|:---|:---|---:|---:|
| Mubemba *et al.* 2020 [1] | yaws-like | *Pan troglodytes verus* (3) | Sangaredi; Haut Niger NP | necropsy; camera trap | 3 | 3 |
| Goldberg *et al.* 2025 [2] | yaws-like | *Papio anubis* (1); *P. t. schweinfurthii* (1); *Allochrocebus lhoesti* (1); *Piliocolobus tephrosceles* (1) | Kibale NP, Uganda | field photograph | 4 | 4 |
| Chuma *et al.* 2018 [3] | yaws-like | *Papio anubis* (2) | Lake Manyara NP; Tarangire NP, Tanzania | clinical photograph | 2 | 2 |
| Knauf *et al.* 2015 [4] | yaws-like | *Chlorocebus sabaeus* (1) | Niokolo-Koba NP, Senegal | field photograph | 1 | 1 |
| Labarrere *et al.* 2026 [6] | yaws-like | *Pan troglodytes verus* (3) | Dindefelo CNR, Senegal | video still | 3 | 1 |
| Ramon *et al.* 2026 [5], Fig. 3a–g | yaws-like | *Papio papio* (7) | Cantanhez NP, Guinea-Bissau | camera trap | 7 | 7 |
| Ramon *et al.* 2026 [5], Suppl. Fig. 1a–f | yaws-like | *Papio papio* (6) | Cantanhez NP, Guinea-Bissau | camera trap | 6 | 5 |
| Hockings *et al.* 2021 [7] | leprosy-like | *Pan troglodytes verus* (7) | Cantanhez NP; Taï NP | camera trap | 7 | 3 |

### 3.3 The field background set

We aimed for 1,500 iNaturalist photos. Quotas were allocated across species × country strata with a square-root fairness rule, capped at 90 images per stratum, and observations were sampled deterministically (seed 42) from the eligible pool of **10,325 observations in 46 strata**. The final set has 1,500 photos, one per observation, from 769 observers and 14 species in 11 countries (Fig. 2). Licences: CC BY-NC 1,252; CC BY 143; CC BY-SA 63; CC BY-NC-SA 23; CC0 19. All images were resized to at most 448 px on the long side.

![Figure 2. Composition of the iNaturalist field background set.](figures/fig2_field_composition.jpg)

**Figure 2.** *(A)* Field images by country. *(B)* Field images by species. *(C)* Photo licences; all five licences permit reuse with attribution.

Three properties of this set matter for the rest of the paper. First, it is not a healthy set. No veterinary inspection took place, and an iNaturalist photo labelled `field_unlabelled` may show a healthy animal, a sick animal, a carcass or an illustration. In an informal visual check of 40 random field images, 38 looked like photographs of live primates, 2 looked like illustrations (a vervet and a gorilla), and none showed an obvious open lesion. This was a single non-expert pass at 448 px, not a prevalence estimate.

Second, the set is not independent of location. Most images are in East Africa (Uganda 360, Tanzania 297, Kenya 273, Rwanda 175) and West Africa (Senegal 133, Côte d'Ivoire 94, Guinea 60, Guinea-Bissau 45). Only 350 of 1,500 images come from the five countries that supply the lesion panels, and only 23.4% lie within 50 km of a published panel site.

Third, observations are clustered. Of 769 observers, 517 contributed one image; the most active observer contributed 46, and the top five contributed 159. The train/test split is therefore made by observer.

### 3.4 Data ethics and content notes

The benchmark re-hosts only images whose licence permits reuse. Every field photo is credited to its observer, with licence and source URL, in `data/field/field_metadata.csv`. Every lesion panel carries its paper, panel letter, licence and URL in `data/lesions/lesion_metadata.csv`. The leprosy and some yaws panels come from openly published clinical figures and include genital or disfiguring lesions; one top-scoring field image shows butchered carcasses. These are already public, openly licensed images, but readers and reusers should expect sensitive content. No animals were contacted or handled for this work, and no human-subject data were collected.

---

## 4. Methods

### 4.1 Framing and label semantics

The task is **visual screening for yaws-like cutaneous lesions**, not diagnosis of *Treponema pallidum* subspecies *pertenue*. A label of `yaws_like` means that the authors of the source paper described the lesion as yaws-like or consistent with treponemal infection. We did not confirm any pathogen, and the panels were not re-scored by a veterinarian or a primate clinician for this project. A label of `leprosy_like` means the source paper described leprosy. `field_unlabelled` means no health information is available. Every metric below is a comparison between these three groups, not an estimate of diagnostic accuracy in wild populations.

### 4.2 Models and embeddings

We used two frozen image encoders, both on CPU, with L2-normalised image and text embeddings:

- **CLIP ViT-B/32** (OpenAI weights via `open_clip`), a general-purpose vision-language model [12].
- **BioCLIP v1** (`hf-hub:imageomics/bioclip`, ViT-B/16), a CLIP-style model trained on tree-of-life images [13].

We attempted to include **BioCLIP 2**, but the model was killed under the 4 GB memory limit available when that run was attempted (exit code 137). It was not retried, and all BioCLIP results refer to v1. Each model embedded all 1,533 images once (`scripts/03_extract_embeddings.py`): 26 yaws-like panels, 7 leprosy panels and 1,500 field images. Field and lesion images were resized to a long side of at most 448 px for storage; the model pre-processing then resized them to its native input size.

### 4.3 Pre-specified prompts and zero-shot scores

Before any field image was scored, we fixed 6 positive prompts and 6 negative prompts that cover ordinary ways to describe the task (`src/prompts.py`):

- Positive: yaws-like skin lesion; ulcer or open sore; close-up photo of a skin lesion; cutaneous lesion; animal with a skin disease; infected skin wound.
- Negative: healthy primate with clear skin; monkey or ape without skin lesions; normal, unbroken skin; wild primate in its natural habitat; healthy animal; intact fur and skin.

For each image, the **ensemble score** is the mean cosine similarity to the 6 positive prompts minus the mean similarity to the 6 negative prompts. We also report the **single prompt pair** “a photo of a primate with a yaws-like skin lesion” versus “a photo of a healthy primate with clear skin”, and all 36 positive × negative pairs individually. To probe photo style without any lesion label, we added two source prompts (“a close-up clinical photograph from a scientific paper”, “a cropped panel from a medical journal figure”) against two field prompts (“a wildlife photograph taken by a citizen scientist”, “a tourist photograph of an animal in a national park”); their difference is the **source-prompt score**.

### 4.4 Evaluation protocol

We split the 1,500 field images into training and test parts **by observer** (754 train images from 384 observers; 746 test images from 385 observers), so no observer appears on both sides. All reported field-specificity thresholds are set on held-out field-test scores. The primary metric is ROC-AUC for separating yaws-like panels from field-test images; because only 26 positives exist, we also report average precision and sensitivity at 90%, 95% and 99% field specificity. Confidence intervals come from 2,000 cluster-bootstrap resamples, resampling yaws individuals (18 groups) and field observations with replacement, and are reported as 95% percentile intervals. These CIs describe variability of this small sample; they do not cure its bias.

We call the field-specificity axis a **proxy**: field images are not confirmed healthy, so a field image that scores high may be a true lesion, a wound, a carcass or a non-lesion feature such as a close-up face. We therefore use “field specificity” and “false-positive proxy”, not “true specificity”. For the probes we also report the mean score per yaws individual compared with field-test images.

### 4.5 Few-shot probes

We trained two simple probes on the frozen embeddings:

1. **Logistic regression** with L2 regularisation, `C = 1`, balanced class weights and 5,000 maximum iterations.
2. **Prototype cosine**: score = image embedding dot (mean yaws embedding minus mean field-train embedding).

Positives were the yaws-like panels; negatives were the 754 field-train images. The main validation is **leave-one-individual-out** (18 folds): all panels of one yaws individual are held out, the probe is trained on the remaining panels and field-train images, and the held-out panels are scored. Pooled out-of-fold scores give the reported ROC-AUC and sensitivity. As a secondary check we ran **leave-one-source-out** (each of the 6 papers held out once, Ramon main and supplementary merged). We also report an **in-sample-positive** probe trained and tested on all 26 panels, to show how much optimism arises when positives are not held out. For confuser and style analyses, the “full” probe is trained on all 26 yaws panels plus field-train images.

### 4.6 Confounding audits

A high yaws-versus-field AUC can arise without any lesion recognition. We ran four audits.

- **Prompt-pair sensitivity.** If zero-shot performance depends on which prompt pair is chosen, the ensemble number is not a stable property of the model. We report all 36 pairs.
- **Source-style classifier.** A logistic regression was trained to separate **all 33 paper panels** (yaws and leprosy together) from field-train images. It never sees a lesion label; it only learns what publication panels look like. We report its AUC on that task and the fraction of yaws panels it flags at 95% field specificity.
- **Leprosy-trained control.** A logistic regression was trained on the 7 leprosy panels versus field-train images, with leave-one-leprosy-individual-out validation, and then applied to yaws panels. If a probe that has never seen a yaws label flags most yaws panels, its yaws score cannot be read as yaws-specific recognition. We also report the reverse: the fraction of leprosy panels flagged by each yaws-trained probe.
- **Style-matched field subset and correlation.** For zero-shot and probes we recomputed AUC using only field-test images in the top quartile of the source-prompt score (the most paper-like field photos). We also computed the Spearman correlation between probe score and source-prompt score across all 1,500 field images, and the cosine similarity between the probe weight vector and the text-derived source direction.

### 4.7 Spatial audit

We assigned each of the 9 published panel sites a rounded centroid (`data/external/known_sites.csv`) and computed haversine distances from every field image to the nearest site. We report shares within 25, 50 and 100 km. Because some iNaturalist records have coarse coordinates, we flagged an image as **country/region precision** when its `place_guess` equals the country name, and report local-precision counts separately. For a 1° grid we computed observer-normalised weights (each image weighted by 1 / number of images from the same observer in that cell) to show where photo coverage comes from many people rather than one keen observer. Finally, as a descriptive check, we compared the mean distance to the nearest site for the top 5% of field images by score with 2,000 random draws of the same size (one-sided empirical p for “closer than chance”), and compared flag rates inside and outside 50 km. These checks are exploratory; flags are mostly non-lesion features, so no causal reading is intended.

### 4.8 Weak localisation (illustrative only)

Most panels lack pixel-level boxes. We did not train a detector. To give a visual sense of where CLIP responds inside a panel, we scored 112 px tiles with 56 px stride (max image side 448 px) with the CLIP prompt ensemble and overlaid the min–max scaled tile score for 6 lesion panels plus the top-scoring field image (`scripts/05_heatmaps.py`). These maps are not evaluated for localisation accuracy and no IoU is reported.

### 4.9 Software and reproducibility

All steps run from the repository root on CPU with Python 3.12 (`requirements.txt`), fixed seed 42, and documented input URLs. `scripts/01_acquire_inat.py` rebuilds the field set and its full metadata table, `02_prepare_lesions.py` downloads and crops the lesion panels, `00_fetch_map_data.py` downloads Natural Earth outlines, `03_extract_embeddings.py` builds the manifest and embeddings, `04_run_experiments.py` produces all metrics, `05_heatmaps.py` the tile maps, `06_spatial.py` the spatial audit, `07_figures.py` the figures, `08_tables.py` the tables, `09_build_pdf.py` this PDF and `10_pack_repo_assets.py` the compact repository images. The environment used 4 CPU cores and 8 GB RAM, with no GPU; embedding CLIP took about one minute and BioCLIP v1 about four minutes. Raw downloads, full-resolution images and model weights are not committed; lesion metadata, headline metric tables, compact figures and attribution tables for the field images are included, and images, full field metadata and embeddings can be rebuilt with scripts 01–03.

---

## 5. Results

### 5.1 What the data can support

The lesion benchmark is in Table 1 and Fig. 1. Its main limitations are visible in the counts: 26 yaws-like panels, 18 individuals, 6 papers, 7 species and 5 countries, with 13 panels from one paper and one species cluster. The leprosy set (7 panels, 3 individuals, 1 species) is only large enough for a confuser check. The field set is larger and more diverse (Fig. 2) but has unknown health status, 22.5% coarse coordinates (338/1,500) and strong observer clustering.

### 5.2 Zero-shot scores depend heavily on the prompt and confuse diseases

Table 2 and Fig. 3 show the zero-shot results; Fig. 4 shows ROC curves.

**Table 2.** Zero-shot results (26 yaws-like panels vs 746 held-out field images). Sensitivity is shown at fixed field-specificity thresholds. “Leprosy flagged” is the share of the 7 leprosy panels above the 95% field-specificity threshold.

| Model | Score | ROC-AUC [95% CI] | AP | Sens @90% | Sens @95% | Sens @99% | Leprosy flagged @95% | Source-prompt AUC |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | Ensemble (6 vs 6) | 0.968 [0.939, 0.991] | 0.731 | 0.885 | 0.846 | 0.577 | 1.000 | 0.916 |
| CLIP ViT-B/32 | Single pair | 0.719 [0.600, 0.836] | 0.251 | 0.385 | 0.308 | 0.154 | 0.429 | 0.916 |
| BioCLIP v1 | Ensemble (6 vs 6) | 0.738 [0.642, 0.819] | 0.135 | 0.308 | 0.192 | 0.077 | 0.286 | 0.549 |
| BioCLIP v1 | Single pair | 0.636 [0.532, 0.730] | 0.056 | 0.077 | 0.077 | 0.038 | 0.000 | 0.549 |

![Figure 3. Score distributions for zero-shot and probe scores.](figures/fig3_score_distributions.jpg)

**Figure 3.** Score distributions for yaws-like panels, leprosy panels and field-test images. Top row: zero-shot ensemble score. Bottom row: probe score (out-of-fold for yaws panels; full probe for leprosy and field). Boxes show the median and interquartile range, whiskers extend to the 5th–95th percentiles, and points are individual images.

![Figure 4. ROC curves for zero-shot, probe and control scores.](figures/fig4_roc.jpg)

**Figure 4.** ROC curves for yaws-like panels against 746 held-out field images. Controls (purple dashed, grey dash-dot) never used a yaws label to separate yaws-like from non-yaws; they show how high a curve can rise from photo style or from another skin disease alone.

With the pre-specified six-prompt ensemble, CLIP reached an AUC of 0.968 (95% CI 0.939–0.991), average precision 0.731, and sensitivity 0.846 at 95% field specificity (95% CI 0.708–0.960). Three observations weaken the interpretation of this figure. The single pre-specified prompt pair reached AUC 0.719, with sensitivity 0.308 at 95% specificity, and across all 36 positive × negative pairs the AUC ranged from 0.523 to 0.971 (median 0.783; mean 0.786, SD 0.121). The high end was driven by the positive prompt “a close-up photo of a skin lesion on a primate”, which scored 0.90–0.97 against every negative prompt (Fig. 7); a close-up is a photo style, and close-ups are common among paper panels. At the 95% field-specificity threshold the CLIP ensemble also flagged 7/7 leprosy panels (100%) as lesion-positive (3/7, or 42.9%, for the single pair). A tool that cannot distinguish leprosy-like from yaws-like skin disease is not yaws-specific, and here it flags leprosy more reliably than yaws. BioCLIP v1 reached AUC 0.738 (95% CI 0.642–0.819) with the ensemble and 0.636 with the single pair, with average precision 0.135 and 0.056 (chance prevalence is 26/772 = 0.034); at 95% field specificity its sensitivity was 0.192 (5/26 panels), and it flagged 2/7 leprosy panels. Tree-of-life pre-training did not rescue small, out-of-domain clinical images here.

Both models also separated paper panels from field photos on the source prompts alone, with AUC 0.916 for CLIP and 0.549 for BioCLIP on yaws panels versus field test. Fig. 7 shows the full prompt-pair grid.

### 5.3 Probes look better, and still fail the leprosy test

Few-shot linear probes on frozen embeddings reached higher scores than zero-shot for both models (Table 3, Fig. 5). Under leave-one-individual-out validation, CLIP logistic regression reached AUC 0.982 (95% CI 0.960–1.000), average precision 0.882, and sensitivity 0.923 at 95% field specificity; its prototype-cosine version reached 0.988 and 0.923. BioCLIP probes reached 0.895 (logistic; sensitivity 0.731) and 0.868 (prototype; sensitivity 0.654). When positives were not held out, both models rose to AUC 1.000 (CLIP) and 0.996 (BioCLIP), showing the expected in-sample optimism.

**Table 3.** Few-shot probes and controls (yaws-like panels vs 746 field-test images). CI: cluster bootstrap over yaws individuals and field observations. “AUC, top style quartile”: evaluation on field-test images in the top quartile of the zero-shot source-prompt score. All confidence intervals assume the small panel set is representative; see Limitations.

| Model | Probe | Protocol | ROC-AUC [95% CI] | Sens @95% | Leprosy flagged @95% | AUC, top style quartile |
|:---|:---|:---|:---|---:|---:|---:|
| CLIP | Logistic regression | Leave-one-individual-out | 0.982 [0.960, 1.000] | 0.923 | 0.857 | 0.964 |
| CLIP | Logistic regression | In-sample positives | 1.000 | 1.000 | 0.857 | — |
| CLIP | Prototype cosine | Leave-one-individual-out | 0.988 [0.973, 1.000] | 0.923 | 0.857 | 0.974 |
| CLIP | Prototype cosine | In-sample positives | 1.000 | 1.000 | 0.857 | — |
| CLIP | Logistic regression | Leave-one-source-out | 0.979 [0.957, 0.996] | 0.885 | 0.857 | 0.955 |
| BioCLIP | Logistic regression | Leave-one-individual-out | 0.895 [0.795, 0.978] | 0.731 | 0.714 | 0.887 |
| BioCLIP | Logistic regression | In-sample positives | 0.996 | 1.000 | 0.714 | — |
| BioCLIP | Prototype cosine | Leave-one-individual-out | 0.868 [0.763, 0.949] | 0.654 | 0.429 | 0.850 |
| BioCLIP | Prototype cosine | In-sample positives | 0.996 | 1.000 | 0.714 | — |
| BioCLIP | Logistic regression | Leave-one-source-out | 0.809 [0.717, 0.894] | 0.423 | 0.714 | 0.788 |

Leave-one-source-out validation gave CLIP AUC 0.979 (95% CI 0.957–0.996; sensitivity 0.885 at 95% specificity) and BioCLIP 0.809 (95% CI 0.717–0.894; sensitivity 0.423). Per-source results (Table S2, `results/loso_folds.csv`) show where BioCLIP breaks: the single Knauf green-monkey panel scored below chance (AUC 0.247) when its paper was held out, and sensitivity at 95% specificity was 0.33, 0.50, 1.00, 0.00, 0.33 and 0.54 across Mubemba, Goldberg, Chuma, Knauf, Labarrere and Ramon folds. CLIP’s per-source sensitivity was 1.00, 1.00, 1.00, 0.00, 0.67 and 1.00; the same Knauf panel was missed there too.

![Figure 5. Summary of AUC, sensitivity and leprosy flag rates.](figures/fig5_metrics_summary.jpg)

**Figure 5.** *(A)* ROC-AUC, *(B)* sensitivity at 95% field specificity, and *(C)* leprosy panels flagged at 95% field specificity, for zero-shot scores, probes and controls. Error bars are 95% cluster-bootstrap intervals where available. Colours separate zero-shot (blue/teal), probe (red) and prototype (orange). Denominators: 26 yaws-like panels, 7 leprosy panels, 746 field-test images.

The same probes, however, flagged most leprosy panels at 95% field specificity: 6/7 (85.7%) for CLIP logistic regression and 5/7 (71.4%) for BioCLIP logistic regression. A lesion detector that fires on leprosy in chimpanzees is detecting, at best, abnormal skin in a close or camera-trap frame. It is not yaws-specific, and on this evidence it cannot be called a yaws screening tool.

### 5.4 Source style and a wrong-disease control explain much of the signal

The confounding audits are summarised in Table 4 and Fig. 6.

**Table 4.** Source-style controls and the cross-disease confuser test. The style classifier used all 33 panels (yaws and leprosy) against field-train images and no lesion label. The leprosy-trained control never saw a yaws panel. All flag rates use the 95% field-test specificity threshold of the relevant score.

| Model | Style classifier AUC (panels vs field) | Style classifier flags yaws | Leprosy-trained control AUC on yaws vs field | Leprosy-trained control flags yaws | Spearman ρ (probe vs source prompt), field |
|:---|---:|---:|---:|---:|---:|
| CLIP ViT-B/32 | 1.000 | 1.000 | 0.973 | 0.885 | 0.404 |
| BioCLIP v1 | 0.992 | 0.923 | 0.695 | 0.231 | 0.009 |

![Figure 6. Confounding audits.](figures/fig6_confounding.jpg)

**Figure 6.** *(A)* Fraction of confuser panels flagged at 95% field specificity by a yaws-trained probe, a leprosy-trained control probe, and a panel-versus-field style classifier. *(B)* Field images: probe score against zero-shot source-prompt score. *(C)* Probe AUC on all field-test images versus the top style quartile. *(D)* AUC for all 36 pre-specified positive × negative prompt pairs; the star is the reported ensemble, the diamond the reported single pair, and the text the median pair.

A classifier that only knows “paper panel versus iNaturalist photo” separates the two groups almost perfectly. Trained on all 33 lesion panels (yaws and leprosy pooled, no lesion label) against field-train images, it reached AUC 1.000 for CLIP and 0.992 for BioCLIP on panels versus field test, and flagged 100% and 92.3% of yaws-like panels at 95% field specificity. The photo genre alone is enough to place almost every yaws-like panel above almost every field photo.

The leprosy-trained control shows the same problem from another direction. A CLIP probe trained on the 7 leprosy panels versus field images, which never saw a yaws panel, reached AUC 0.973 when applied to yaws-like panels versus field test, and flagged 88.5% (23/26) of yaws-like panels at 95% field specificity. For BioCLIP the same control reached AUC 0.695 and flagged 23.1% (6/26). A large part of the CLIP probe’s apparent yaws skill is therefore “looks like a lesion close-up from a paper”, a property that leprosy panels share.

Probe scores also track photo style across field images. Across the 1,500 field images, the CLIP probe score correlated with the zero-shot source-prompt score at Spearman ρ = 0.404 (BioCLIP 0.009). The cosine similarity between the probe weight vector and the text-derived source direction was 0.158 for CLIP and 0.325 for BioCLIP, so the probe direction overlaps only partly with the explicit style direction. Restricting evaluation to the most paper-like field images (top style quartile) did not remove separation: CLIP probe AUC fell from 0.982 to 0.964 and BioCLIP from 0.895 to 0.887, while prototype-cosine AUC stayed at 0.974 and 0.850. Two readings fit this. Either the panels really do contain lesion features, or the lesion signal is a close-up or camera-trap appearance that survives within the most paper-like field photos. The leprosy control favours the second reading for CLIP.

Prompt choice also changes the zero-shot results. Fig. 7 shows every positive × negative prompt pair. For CLIP, three prompts with “close-up”, “ulcer or open sore” or “infected skin wound” paired with an “animal disease/healthy animal” negative sit at AUC 0.86–0.97, while pairs using “without skin lesions” or “yaws-like lesion” alone sit near 0.52–0.75. For BioCLIP no pair exceeds 0.75 and some fall to 0.51. A single chosen prompt could therefore demonstrate strong performance or none at all.

![Figure 7. Prompt-pair sensitivity.](figures/fig7_prompt_heatmaps.jpg)

**Figure 7.** ROC-AUC for yaws-like panels versus 746 field-test images for all 36 pre-specified positive × negative prompt pairs, for CLIP ViT-B/32 (left) and BioCLIP v1 (right).

The top-ranked CLIP field images (10 reviewed informally, non-expert, at 448 px) were close-up portraits of monkeys and chimpanzees, several open-mouthed or feeding faces, and camera-trap frames with brand overlays and timestamps; one image (FIELD_1333) showed butchered monkey carcasses in a bucket. None of the ten showed an obvious open skin lesion. This matches the quantitative picture: the probe rewards the framing and genre of lesion photos, not the lesion itself.

### 5.5 Weak localisation maps are plausible but unvalidated

Tile-level CLIP heatmaps for six lesion panels and one field image are shown in Fig. 10. The peak tile landed on or next to the described lesion region in several panels (e.g. the nose in YL_004, the face in YL_009, the hindquarter/tail region in YL_025, the facial nodules in LP_004), but was diffuse or ambiguous in YL_014, and in the field image FIELD_0313 the peak sat on the mouth/nose area of a close-up face with no obvious lesion. Tile peak scores were small in absolute terms (0.010–0.053). We did not score these maps against ground-truth boxes, so they are illustrations only. They show that a zero-shot CLIP score has some spatial structure; they do not show that it localises lesions reliably.

### 5.6 Spatial coverage is thin and mostly far from known sites

Fig. 8 maps the field images and the 9 published panel sites; Fig. 9 and Table 5 summarise coverage.

![Figure 8. Map of field images and published panel sites.](figures/fig8_map.jpg)

**Figure 8.** *(A)* Raw locations of 1,500 iNaturalist field images (blue dots) and the 9 sites of the published lesion panels (red triangles, numbered). *(B)* Observer-normalised image density on a 1° grid; each image is weighted by 1 / number of images from the same observer in that cell. Country outlines: Natural Earth 1:110m [16].

**Table 5.** Distance from 1,500 iNaturalist field images to the nearest of 9 published panel sites. “Local precision” excludes records whose place name equals the country name.

| Nearest-site band | Field images | Of which local-precision coordinates |
|:---|:---|:---|
| ≤ 25 km | 299 (19.9%) | 121 |
| ≤ 50 km | 351 (23.4%) | 161 |
| ≤ 100 km | 474 (31.6%) | 275 |
| All field images | 1,500 (100%) | 1,162 |
| Country/region-level coordinates | 338 (22.5%) | — |

Only **23.4%** of field images lie within 50 km of a published panel site, and 22.5% of records have only country-level coordinates; the median nearest-site distance is **200 km**. If the spatial distribution of field photos drove the analysis, it did not do so by sampling the outbreak sites: raw coverage is concentrated in Uganda, Kenya, Rwanda and Tanzania (around Kibale, Tarangire and Lake Manyara), while Cantanhez has only 34 field images within 50 km (45 field images come from Guinea-Bissau in total).

![Figure 9. Spatial coverage and proximity of top flags.](figures/fig9_spatial_coverage.jpg)

**Figure 9.** *(A)* Distribution of distance from each field image to its nearest published panel site, with the share within 25, 50 and 100 km. *(B)* Share of field images above the within-split 95th percentile of each score, inside versus beyond 50 km. These are descriptive comparisons; no claim of site association is made.

Top-5% flagged field images are **not closer** to published sites than random field images: mean distance to the nearest site was 294 km for CLIP probe flags (one-sided permutation p = 0.82), 306 km for CLIP zero-shot (p = 0.89), 292 km for BioCLIP probe (p = 0.80) and 261 km for BioCLIP zero-shot (p = 0.53), against an all-image mean of 260 km. Flag rates within versus beyond 50 km were 7.4% versus 4.3% for the CLIP probe and 6.8% versus 4.4% for CLIP zero-shot, and about 4.8% versus 5.0% for both BioCLIP scores; the within-50 km subsets are small (n = 351 images, several with coarse coordinates), so this small excess is weak and descriptive. It does not suggest that the probe is finding lesions near known outbreaks; if anything, flags are spread across ordinary close-up photos from well-photographed parks.

![Figure 10. Illustrative tile-level CLIP heatmaps.](figures/fig10_heatmap_montage.jpg)

**Figure 10.** Illustrative tile-level CLIP heatmaps for six lesion panels (YL_004, YL_005, YL_009, YL_014, YL_025, LP_004) and one field image. In each pair, the left image is the panel and the right image is the overlaid, min–max scaled tile score with the peak tile outlined in cyan. These maps are not a trained detector and were not scored against ground-truth boxes.

---

## 6. Discussion

### 6.1 What the headline numbers measure

The strongest zero-shot result in this study, a CLIP AUC of 0.968, would look publishable if it were reported alone. Four other results in the same analysis argue against that reading. First, the score collapses when the prompt changes: one prompt pair gives AUC 0.719 and the 36-pair range starts at 0.523, and the highest-scoring prompt asks for a close-up, which describes how paper panels are cropped. Second, the model that scored highest on yaws also flagged all seven leprosy panels at the operating threshold. Third, the two controls with no yaws labels, a panel-versus-field style classifier and a leprosy-trained probe, flagged 88.5–100% of yaws panels for CLIP. Fourth, the top-ranked field images were close-up faces and camera-trap frames, plus a photograph of butchered carcasses, and none showed an obvious open lesion on review. One explanation fits all four: CLIP learned what a lesion close-up from a paper looks like, both yaws and leprosy panels look like that, and the field photos mostly do not.

BioCLIP tells a different but equally cautionary story. Its zero-shot scores were weak (AUC 0.738 at best, 0.192 sensitivity at 95% specificity), and its probe AUC fell from 0.895 with held-out individuals to 0.809 with held-out papers, with the single Knauf panel below chance when its paper was unseen. Tree-of-life pre-training [13] gives a stronger image encoder for natural history photos, but it did not supply lesion recognition from 26 panels.

### 6.2 Why a high AUC does not show clinical usefulness here

Three properties of this benchmark inflate any yaws-versus-field comparison. The first is extreme domain separation. The positives are tight crops of lesions from figures, often camera-trap or clinical close-ups, while the negatives are mostly whole or half-body wildlife photos at up to 448 px. Any representation that captures framing, crop, lighting and overlaid camera text will separate them, and the style classifier does exactly that with AUC 1.000. The second is the small, clustered positive set. With 26 panels from 18 animals and 6 papers, a single paper or animal can swing the pooled AUC; leave-one-individual-out removes direct individual leakage, but it cannot remove source-level style, species or camera effects shared across individuals. The third is the absence of true field positives and negatives. The field set is unlabelled, so a high-scoring field image may be a true lesion, a wound, a carcass or a non-lesion feature, and we cannot compute true specificity, true field sensitivity or positive predictive value. Under a realistic prevalence, likely far below 1% in wild primate photos, even a 95% field-specificity screen would generate mostly false alarms unless a person reviewed the top-score region.

What, then, can this benchmark support? It supports triage research: exploring whether a model can rank public photos so that a human reviewer sees suspect frames sooner. For that use the relevant question is not AUC against paper panels but recall at a fixed human review budget under realistic, source-shifted conditions, with expert labels from camera-trap surveys. We did not have such labels, and our results argue that they should be built before any field claim is made.

### 6.3 Requirements for a fit-for-purpose dataset

Murray *et al.* [11] showed the productive route for leprosy: a curated video dataset from 48 camera traps (303 videos, 71,508 frames), expert-defined labels, and track-level aggregation to handle repeated frames of the same individual. Our audit points to seven requirements for a comparable yaws-like dataset.

1. Expert labels. A veterinarian or wildlife clinician must label lesion presence, type and body site, with confidence notes, and distinguish yaws-like from leprosy-like, wound, parasite, congenital and non-lesion appearances.
2. Confirmed and unconfirmed strata. Record whether a case was pathogen-confirmed (for example, serology or lesion testing at the time), and never pool confirmed and visually suspected cases without a flag.
3. Individual and source identifiers. Group frames by camera, session, animal and paper, so validation can hold out individuals, cameras and sites rather than frames.
4. Hard negatives from the same source. Include close-up faces, camera-trap frames of healthy animals and animals with other skin conditions, from the same cameras and parks. Random iNaturalist photos are the wrong negatives because they differ in style.
5. Prevalence-realistic evaluation. Report precision-recall under the real base rate, not balanced accuracy only, and report sensitivity at a fixed expert-review budget.
6. Localisation ground truth. If localisation is claimed, annotate boxes or masks and report IoU. Unvalidated heatmaps should not be used as detector evidence.
7. Licence and sensitive-content review. Record photo-level licences and attribution, and flag images with carcasses, genital lesions or disfigurement before release.

### 6.4 Lessons for data audits of wildlife disease images

Some practical habits generalise beyond yaws. Writing down the feasibility threshold first made the negative result uncontroversial. Freezing the prompt bank before seeing field scores made prompt sensitivity measurable. Splitting by observer, individual and source, and adding a wrong-disease control and a style classifier, caught an overstatement that a single AUC would have hidden. Reporting the spatial coverage exposed a coverage gap that balanced sampling by country could not fix. None of these steps requires a large budget; all of them change the conclusion.

The broader message is not that vision-language models are useless for wildlife health. It is that public image availability and public image suitability are different things. The open image commons has plenty of primates and very few labelled yaws-like lesions. A 2025 review found yaws absent from camera-trap health studies [10]; until field teams share curated frames, the limiting factor is data, not model architecture.

---

## 7. Limitations

The positive set is small and clustered. Twenty-six yaws-like panels from 18 individuals are far below the 50–100 target. Thirteen panels come from one paper (Ramon *et al.* [5]); three come from a single chimpanzee (Labarrere *et al.* [6]); one is a necropsy photo and three are video stills. Species and site coverage is uneven: 13 panels are Guinea baboons in Cantanhez, while chimpanzees, baboons, colobus, L’Hoest’s monkeys and green monkeys are represented by one to six panels each. All confidence intervals reflect this sample and are wide; they do not remove selection bias from how the panels were found.

The labels are borrowed from captions. `yaws_like` and `leprosy_like` reflect the source authors’ descriptions. We did not confirm pathogen or re-adjudicate any panel with experts. Some lesions have other possible causes (wounds, other infections). The original papers describe these cases with appropriate caution; our benchmark inherits that caution and should not be cited as a set of confirmed treponemal infections.

The field images are unlabelled. The 1,500 iNaturalist photos are a background set, not healthy controls. Their health status is unknown; some may show lesions, wounds or corpses; two of 40 images in an informal check looked like illustrations. All field-specificity numbers are therefore proxies. We also did not check for duplicate animals across photos or observers, though photos come from distinct observations and the train/test split is by observer.

The prompt bank is small and was frozen in advance. It covers common phrasings but is not exhaustive. Prompt sensitivity was large for CLIP, and different wording, negative prompts, or prompt ensembling schemes could shift the numbers. That is part of the finding, not a nuisance.

Only CLIP ViT-B/32 and BioCLIP v1 ViT-B/16 were evaluated. BioCLIP 2 was killed by a 4 GB memory limit during an early attempt and was not retried. Larger, fine-tuned or newer vision-language models, or models specialised for wildlife camera traps, might behave differently. The ranking and the confounding pattern could change, although the structural problem, paper panels versus field photos, does not depend on a particular encoder.

There is no detector and no quantitative localisation. There are no pixel-level boxes, so we did not train YOLO-style models. The tile maps in Fig. 10 are illustrative and were not scored.

The spatial analysis is coarse and exploratory. Site centroids are rounded; field coordinates are truncated or coarse for 338 images; a 50 km radius ignores habitat and survey effort; the permutation test for top flags uses neighbouring photos that are not independent. The small within-50 km excess in flag rate must not be read as a site association.

The qualitative review is non-expert. The review of the top-10 field images and of the 40-image field sample was done by the project authors at 448 px without veterinary training. It is useful for describing failure modes, not for estimating lesion prevalence.

No field sensitivity or predictive value can be estimated. Because there are no confirmed field positives, this paper cannot estimate how well any score would find real cases in camera-trap or park photos. Every metric is a comparison against the 26-panel set and the 1,500-photo background set.

---

## 8. Ethics, licences and data statement

No animals were contacted, handled or sampled. No human-subject data were collected. All field photos were publicly available on iNaturalist under licences that permit reuse (CC0, CC BY, CC BY-NC, CC BY-SA, CC BY-NC-SA); each row of `data/field/field_metadata.csv` records the observer, photo licence, attribution string, photo page and observation page. Reusers must follow those licences; in particular, many field photos are non-commercial (NC) and cannot be used commercially without permission. The field photos are included at reduced size (long side ≤ 448 px) for research and benchmarking; the original files remain at iNaturalist.

Lesion panels come from CDC *Emerging Infectious Diseases* (public domain) and CC BY 4.0 papers, with attribution in `data/lesions/lesion_metadata.csv` and Table 1. Each is a crop of a published figure; the only modification is cropping. The code in this repository is released under the MIT licence (`LICENSE`). That licence covers our code and derived tables only; it does not relicense third-party images or text, which remain under their own licences. Some panels and one flagged field image contain clinical, genital, disfiguring or carcass content; they were publicly and openly licensed by their authors, but institutions or readers may prefer to filter them.

---

## 9. Reproducibility

All results can be rebuilt from the repository root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_acquire_inat.py      # downloads data/field and full metadata (network)
python scripts/02_prepare_lesions.py   # downloads and crops data/lesions (network)
python scripts/03_extract_embeddings.py --model clip_vitb32 --cache work/hf_cache
python scripts/03_extract_embeddings.py --model bioclip_v1 --cache work/hf_cache
python scripts/04_run_experiments.py
python scripts/05_heatmaps.py
python scripts/06_spatial.py
python scripts/07_figures.py
python scripts/08_tables.py
python scripts/09_build_pdf.py         # rebuilds paper/paper.pdf
```

Seeds are fixed (42) for sampling, the field split and bootstrap resampling. Network access is needed for scripts 01–03 and for the Natural Earth country file in `data/external/`; all other steps run offline from the repository contents. Data and code are available at [github.com/Zoe4370/primate-skin-yaws-screening](https://github.com/Zoe4370/primate-skin-yaws-screening). The analysis environment was Python 3.12, CPU-only, 4 cores and 8 GB RAM. Values in the text are rounded from `results/*.csv` and `results/*.json`; the snapshot date of the analysis is 19 December 2026.

---

## 10. Conclusion

We set out to test whether public online images could support visual screening of wild primates for yaws-like skin lesions. At present they cannot. Open sources hold only 26 usable panels from 18 animals and 6 papers, below our pre-set feasibility threshold. On that small set, CLIP and BioCLIP produce scores that look impressive at a glance, but those scores change with the prompt, flag almost all leprosy panels, are reproduced by classifiers that never saw a yaws label, and land on close-up faces and camera-trap frames rather than clear lesions. Only a quarter of the field photos sit within 50 km of a published site.

This is a negative result about data, not about the idea itself. Automated triage could help wildlife health teams if it is trained and tested on expert-labelled, source-matched imagery from the populations it will screen. The 26-panel benchmark, the leprosy confuser set, the 1,500-photo field set, the code and the audit in this repository are a small and honest starting point, and they are a warning against mistaking photo style for pathology.

---

## References

[1] Mubemba B, et al. (2020). Emerging Infectious Diseases 26(6):1283–1286. https://doi.org/10.3201/eid2606.191713

[2] Goldberg TL, et al. (2025). Emerging Infectious Diseases 31(4):799–803. https://doi.org/10.3201/eid3104.241562

[3] Chuma IS, et al. (2018). Emerging Infectious Diseases 24(6):1002–1009. https://doi.org/10.3201/eid2406.180037

[4] Knauf S, et al. (2015). PLOS ONE 10(11):e0143100. https://doi.org/10.1371/journal.pone.0143100

[5] Ramon M, et al. (2026). EcoHealth. https://doi.org/10.1007/s10393-026-01799-1 (open access, PMC13823895)

[6] Labarrere et al. (2026). iScience. https://doi.org/10.1016/j.isci.2026.117214 (open access, PMC13571651)

[7] Hockings KJ, et al. (2021). Leprosy in wild chimpanzees. Nature 598:652–656. Open access, PMC8550970.

[8] Knauf S, et al. (2018). Emerging Microbes & Infections 7:157.

[9] Zimmerman DM, et al. (2019). Emerging Infectious Diseases 25(11).

[10] Barroso P, Palencia P (2025). Journal of Applied Ecology 62(11):2894–2913. https://doi.org/10.1111/1365-2664.70171

[11] Murray KI, et al. (2026). Automating visual recognition of leprosy in wild chimpanzees. arXiv:2607.17395 [preprint, submitted 19 July 2026]. https://doi.org/10.48550/arXiv.2607.17395

[12] Radford A, et al. (2021). Learning transferable visual models from natural language supervision. ICML 2021. arXiv:2103.00020.

[13] Stevens S, et al. (2024). BioCLIP: a vision foundation model for the tree of life. CVPR 2024. arXiv:2311.18803.

[14] Geirhos R, et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence 2:665–673. https://doi.org/10.1038/s42256-020-00257-z

[15] iNaturalist. https://www.inaturalist.org (observations API accessed 19 December 2026).

[16] Natural Earth. Admin 0 – Countries, 1:110m (public domain). https://www.naturalearthdata.com

---

## Appendix A. Pre-specified prompt bank

| Positive (yaws-like) prompts | Negative (healthy) prompts |
|:---|:---|
| a photo of a primate with a yaws-like skin lesion | a photo of a healthy primate with clear skin |
| a photo of a monkey or ape with an ulcer or open skin sore | a wildlife photograph of a monkey or ape without skin lesions |
| a close-up photo of a skin lesion on a primate | a photo of a primate with normal, unbroken skin |
| a wildlife photograph of a primate with a cutaneous lesion | a photo of a wild primate in its natural habitat |
| a photo of an animal with a skin disease | a photo of a healthy animal |
| a photo of a primate with an infected skin wound | a photo of a primate with intact fur and skin |

Source prompts: positive = “a close-up clinical photograph from a scientific paper”, “a cropped panel from a medical journal figure”; negative = “a wildlife photograph taken by a citizen scientist”, “a tourist photograph of a park animal”. Full text is in `src/prompts.py`.

## Appendix B. Supplementary tables and files

- **Table S1.** Field dataset counts by species and country, and licence counts: `results/descriptive_stats.json`.
- **Table S2.** Leave-one-source-out folds: `results/loso_folds.csv`.
- **Table S3.** Prompt-pair sensitivity (36 prompt pairs per model, 72 rows in total): `results/prompt_sensitivity.csv`.
- **Table S4.** Highest-scoring field images: `results/field_top_flags.csv`.
- **Per-image scores:** `results/per_image_scores.csv`. **Spatial grid:** `results/spatial_grid.csv`. **Tile-map summary:** `results/heatmap_tiles.csv`.
- **Metadata:** `data/field/field_metadata.csv`, `data/lesions/lesion_metadata.csv`, `data/derived/manifest.csv`. **Site coordinates:** `data/external/known_sites.csv`.

