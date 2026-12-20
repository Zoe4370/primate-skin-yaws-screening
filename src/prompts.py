"""Pre-specified text prompts for zero-shot scoring.

The prompt bank was fixed before any field images were scored. It contains
several ordinary ways a person might describe a cutaneous lesion or a healthy
primate, so the zero-shot result does not depend on one lucky phrase.
"""

YAWS_PROMPTS = [
    "a photo of a primate with a yaws-like skin lesion",
    "a photo of a monkey or ape with an ulcer or open skin sore",
    "a close-up photo of a skin lesion on a primate",
    "a wildlife photograph of a primate with a cutaneous lesion",
    "a photo of an animal with a skin disease",
    "a photo of a primate with an infected skin wound",
]

HEALTHY_PROMPTS = [
    "a photo of a healthy primate with clear skin",
    "a wildlife photograph of a monkey or ape without skin lesions",
    "a photo of a primate with normal, unbroken skin",
    "a photo of a wild primate in its natural habitat",
    "a photo of a healthy animal",
    "a photo of a primate with intact fur and skin",
]

SINGLE_YAWS = "a photo of a primate with a yaws-like skin lesion"
SINGLE_HEALTHY = "a photo of a healthy primate with clear skin"

# Prompts for an exploratory check that image embeddings encode source style.
SOURCE_PROMPTS = {
    "clinical_or_paper": [
        "a close-up clinical photograph from a scientific paper",
        "a cropped panel from a medical journal figure",
    ],
    "field_or_citizen_science": [
        "a wildlife photograph taken by a citizen scientist",
        "a tourist photograph of an animal in a national park",
    ],
}
