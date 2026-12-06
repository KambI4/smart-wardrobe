"""Compare each requested visual property with plausible alternatives on the same garment."""
from functools import lru_cache

import numpy as np
from ml.attributes import ATTRIBUTES, matches

FAMILIES = (
    "black white gray brown beige red pink orange yellow green blue purple olive navy burgundy".split(),
    ["sleeveless", "long sleeves", "short sleeves"],
    ["striped", "plaid", "floral", "solid color", "polka dot"],
    ["denim", "leather", "lace", "plain cotton", "wool", "silk"],
    ["wide leg", "straight leg", "skinny"],
    ["cropped", "full length"],
)
NOUNS = {"jackets": "jacket", "skirts": "skirt", "dresses": "dress", "pants": "pants", "tops": "top"}


class VisualChecks:
    def __init__(self, encoder):
        self.encoder = encoder
        self.vectors = lru_cache(maxsize=128)(self._vectors)

    def _vectors(self, noun, family):
        return self.encoder.texts([f"a catalog photo of a {noun}, {term}" for term in family])

    def margins(self, embeddings, category, terms, english):
        noun = next((word for word in ("jeans", "blouse", "sweater", "t-shirt") if matches(word, english)), NOUNS[category])
        checks = {}
        for family in FAMILIES:
            wanted = [term for term in terms if term in family]
            if len(wanted) != 1:
                continue
            term = wanted[0]
            if category == "jackets" and term == "gray":
                continue  # the existing outer-panel estimate handles layered jackets
            scores = embeddings @ self.vectors(noun, tuple(family)).T
            index = family.index(term)
            checks[term] = scores[:, index] - np.max(np.delete(scores, index, axis=1), axis=1)
        alternatives = {"jeans": ("jeans", "dress pants", "sweatpants"),
                        "blouse": ("blouse", "sweater", "tank top", "t-shirt"),
                        "sweater": ("sweater", "blouse", "t-shirt"),
                        "t-shirt": ("t-shirt", "blouse", "sweater")}
        if noun in alternatives:
            family = alternatives[noun]
            vectors = self.vectors("garment", family)
            scores = embeddings @ vectors.T
            checks[noun] = scores[:, 0] - scores[:, 1:].max(axis=1)
        return checks


def weak_features(margins, position, item):
    """Allow a near-tie for a feature explicitly named in the product metadata."""
    title = " ".join(item.get(field) or "" for field in ("category3", "category2"))
    weak = []
    for feature, values in margins.items():
        named = matches(ATTRIBUTES.get(feature, feature), title)
        threshold = -.010 if named else -.005
        if values[position] < threshold:
            weak.append(feature)
    return weak