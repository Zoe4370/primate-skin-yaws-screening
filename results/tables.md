## Table 1. Published lesion panels in the benchmark

| Source                                                   | Label        | Species (panels)                                                                                                       | Site(s)                                             | Setting                          |   Panels |   Individuals | Licence                 |
|:---------------------------------------------------------|:-------------|:-----------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------|:---------------------------------|---------:|--------------:|:------------------------|
| Mubemba et al. 2020, Emerg. Infect. Dis. 26(6):1283–1286 | yaws-like    | *Pan troglodytes verus* (3)                                                                                            | Haut Niger National Park; Sangaredi                 | camera trap; necropsy photograph |        3 |             3 | Public domain (CDC EID) |
| Goldberg et al. 2025, Emerg. Infect. Dis. 31(4):799–803  | yaws-like    | *Papio anubis* (1); *Pan troglodytes schweinfurthii* (1); *Allochrocebus lhoesti* (1); *Piliocolobus tephrosceles* (1) | Kibale National Park                                | field photograph                 |        4 |             4 | Public domain (CDC EID) |
| Chuma et al. 2018, Emerg. Infect. Dis. 24(6):1002–1009   | yaws-like    | *Papio anubis* (2)                                                                                                     | Lake Manyara National Park; Tarangire National Park | clinical photograph              |        2 |             2 | Public domain (CDC EID) |
| Knauf et al. 2015, PLOS ONE 10(11):e0143100              | yaws-like    | *Chlorocebus sabaeus* (1)                                                                                              | Niokolo-Koba National Park                          | field photograph                 |        1 |             1 | CC BY 4.0               |
| Labarrere et al. 2026, iScience (PMC13571651)            | yaws-like    | *Pan troglodytes verus* (3)                                                                                            | Dindefelo Community Nature Reserve                  | video still                      |        3 |             1 | CC BY 4.0               |
| Hockings et al. 2021, Nature 598:652–656, Fig. 1a–g      | leprosy-like | *Pan troglodytes verus* (7)                                                                                            | Cantanhez National Park; Taï National Park          | camera trap                      |        7 |             3 | CC BY 4.0               |
| Ramon et al. 2026, EcoHealth, Fig. 3a–g                  | yaws-like    | *Papio papio* (7)                                                                                                      | Cantanhez National Park                             | camera trap                      |        7 |             7 | CC BY 4.0               |
| Ramon et al. 2026, EcoHealth, Suppl. Fig. 1a–f           | yaws-like    | *Papio papio* (6)                                                                                                      | Cantanhez National Park                             | camera trap                      |        6 |             5 | CC BY 4.0               |

## Table 2. Zero-shot results (26 yaws-like panels vs 746 held-out field images)

| Model                 | Score                    | ROC-AUC [95% CI]     |    AP |   Sens @90% spec |   Sens @95% spec |   Sens @99% spec |   Leprosy flagged @95% |   Source-prompt AUC |
|:----------------------|:-------------------------|:---------------------|------:|-----------------:|-----------------:|-----------------:|-----------------------:|--------------------:|
| CLIP ViT-B/32         | Prompt ensemble (6 vs 6) | 0.968 [0.939, 0.991] | 0.731 |            0.885 |            0.846 |            0.577 |                  1     |               0.916 |
| CLIP ViT-B/32         | Single prompt pair       | 0.719 [0.600, 0.836] | 0.251 |            0.385 |            0.308 |            0.154 |                  0.429 |               0.916 |
| BioCLIP v1 (ViT-B/16) | Prompt ensemble (6 vs 6) | 0.738 [0.642, 0.819] | 0.135 |            0.308 |            0.192 |            0.077 |                  0.286 |               0.549 |
| BioCLIP v1 (ViT-B/16) | Single prompt pair       | 0.636 [0.532, 0.730] | 0.056 |            0.077 |            0.077 |            0.038 |                  0     |               0.549 |

## Table 3. Few-shot probes and controls (yaws-like panels vs 746 field-test images)

| Model                 | Probe                     | Protocol                         | ROC-AUC [95% CI]     |   Sens @95% spec |   Leprosy flagged @95% | AUC, top style quartile   |
|:----------------------|:--------------------------|:---------------------------------|:---------------------|-----------------:|-----------------------:|:--------------------------|
| CLIP ViT-B/32         | Logistic regression (C=1) | Leave-one-individual-out         | 0.982 [0.960, 1.000] |            0.923 |                  0.857 | 0.964                     |
| CLIP ViT-B/32         | Logistic regression (C=1) | In-sample positives (optimistic) | 1.000                |            1     |                  0.857 | —                         |
| CLIP ViT-B/32         | Prototype cosine          | Leave-one-individual-out         | 0.988 [0.973, 1.000] |            0.923 |                  0.857 | 0.974                     |
| CLIP ViT-B/32         | Prototype cosine          | In-sample positives (optimistic) | 1.000                |            1     |                  0.857 | —                         |
| CLIP ViT-B/32         | Logistic regression (C=1) | Leave-one-source-out             | 0.979 [0.957, 0.996] |            0.885 |                  0.857 | 0.955                     |
| BioCLIP v1 (ViT-B/16) | Logistic regression (C=1) | Leave-one-individual-out         | 0.895 [0.795, 0.978] |            0.731 |                  0.714 | 0.887                     |
| BioCLIP v1 (ViT-B/16) | Logistic regression (C=1) | In-sample positives (optimistic) | 0.996                |            1     |                  0.714 | —                         |
| BioCLIP v1 (ViT-B/16) | Prototype cosine          | Leave-one-individual-out         | 0.868 [0.763, 0.949] |            0.654 |                  0.429 | 0.850                     |
| BioCLIP v1 (ViT-B/16) | Prototype cosine          | In-sample positives (optimistic) | 0.996                |            1     |                  0.714 | —                         |
| BioCLIP v1 (ViT-B/16) | Logistic regression (C=1) | Leave-one-source-out             | 0.809 [0.717, 0.894] |            0.423 |                  0.714 | 0.788                     |

## Table 4. Source-style controls and cross-disease confuser test

| Model                 |   Style classifier AUC (all 33 panels vs field) |   Style classifier flags yaws @95% |   Leprosy-trained control AUC on yaws vs field |   Leprosy-trained control flags yaws @95% |   Spearman ρ (probe vs source prompt), field |
|:----------------------|------------------------------------------------:|-----------------------------------:|-----------------------------------------------:|------------------------------------------:|---------------------------------------------:|
| CLIP ViT-B/32         |                                           1     |                              1     |                                          0.973 |                                     0.885 |                                        0.404 |
| BioCLIP v1 (ViT-B/16) |                                           0.992 |                              0.923 |                                          0.695 |                                     0.231 |                                        0.009 |

## Table 5. Spatial coverage of the 1,500 iNaturalist field images (9 published panel sites)

| Nearest-site band                | Field images   | Of which local-precision coordinates   |
|:---------------------------------|:---------------|:---------------------------------------|
| ≤ 25 km                          | 299 (19.9%)    | 121                                    |
| ≤ 50 km                          | 351 (23.4%)    | 161                                    |
| ≤ 100 km                         | 474 (31.6%)    | 275                                    |
| All field images                 | 1500 (100%)    | 1162                                   |
| Country/region-level coordinates | 338            | —                                      |
