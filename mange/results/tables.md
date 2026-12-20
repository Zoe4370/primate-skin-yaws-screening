# Mange study tables

## Dataset

- Photos: 1906 (952 reported-mange, 954 controls), 1435 observer logins.
- Species x country counts are matched 1:1 between classes by construction (seed 42).
- Positive label evidence: text 728, project 160, project+text 64.

## Validation summary (probe = logistic regression on CLIP/BioCLIP image embeddings)

### CLIP ViT-B/32

| Protocol | AUC | Sens@95% | n pos / neg |
|:---|---:|---:|:---|
| observer_grouped_5fold_cv | 0.794 | 0.380 | 952 / 954 |
| geography_holdout_train_US_test_CA | 0.793 | 0.342 | 120 / 120 |
| geography_holdout_train_CA_test_US | 0.734 | 0.304 | 832 / 834 |
| label_source_holdout_project_to_text | 0.649 | 0.151 | 728 / 478 |
| label_source_holdout_text_to_project | 0.774 | 0.344 | 224 / 478 |
| research_grade_positives_only_cv | 0.792 | 0.374 | 938 / 954 |
| zero-shot ensemble | 0.541 | 0.083 | 952 / 954 |
| metadata only (both models) | 0.665 | 0.190 | 952 / 954 |

Primate panels flagged at the 95% control cut-off: yaws-like 34.6% (26), leprosy-like 42.9% (7). AUC yaws vs controls 0.851; leprosy vs controls 0.888.

### BioCLIP v1

| Protocol | AUC | Sens@95% | n pos / neg |
|:---|---:|---:|:---|
| observer_grouped_5fold_cv | 0.816 | 0.428 | 952 / 954 |
| geography_holdout_train_US_test_CA | 0.829 | 0.383 | 120 / 120 |
| geography_holdout_train_CA_test_US | 0.749 | 0.304 | 832 / 834 |
| label_source_holdout_project_to_text | 0.649 | 0.137 | 728 / 478 |
| label_source_holdout_text_to_project | 0.757 | 0.263 | 224 / 478 |
| research_grade_positives_only_cv | 0.817 | 0.432 | 938 / 954 |
| zero-shot ensemble | 0.638 | 0.141 | 952 / 954 |
| metadata only (both models) | 0.665 | 0.190 | 952 / 954 |

Primate panels flagged at the 95% control cut-off: yaws-like 50.0% (26), leprosy-like 14.3% (7). AUC yaws vs controls 0.893; leprosy vs controls 0.819.

## Within-state AUC (out-of-fold probe scores; states with >=15 photos per class)

| model       | state         |   n_pos |   n_neg |   auc |
|:------------|:--------------|--------:|--------:|------:|
| clip_vitb32 | (blank/other) |     514 |     552 | 0.79  |
| clip_vitb32 | CO            |      34 |      25 | 0.742 |
| clip_vitb32 | MA            |      27 |      21 | 0.794 |
| clip_vitb32 | ON            |      45 |      41 | 0.759 |
| clip_vitb32 | TX            |      27 |      28 | 0.791 |
| clip_vitb32 | VA            |      33 |      25 | 0.752 |
| bioclip_v1  | (blank/other) |     514 |     552 | 0.811 |
| bioclip_v1  | CO            |      34 |      25 | 0.666 |
| bioclip_v1  | MA            |      27 |      21 | 0.757 |
| bioclip_v1  | ON            |      45 |      41 | 0.849 |
| bioclip_v1  | TX            |      27 |      28 | 0.948 |
| bioclip_v1  | VA            |      33 |      25 | 0.847 |
