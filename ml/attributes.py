"""Shortlist demo photos by explicit garment and attributes, before CLIP ranking."""
import re
import sqlite3
from contextlib import closing
from functools import lru_cache


CATEGORIES = {
    "dresses": r"dress(?:es)?|gowns?",
    "skirts": r"skirts?",
    "pants": r"pants|trousers|jeans|leggings|joggers",
    "jackets": r"jackets?|blazers?|coats?",
    "tops": r"tops?|blouses?|shirts?|sweaters?|t-shirts?",
}
ATTRIBUTES = {
    "olive": r"olive",
    "burgundy": r"burgundy|maroon|bordeaux|wine[- ]red",
    "navy": r"navy(?:[- ]blue)?|dark[- ]blue",
    "green": r"green",
    "blue": r"blue", "red": r"red", "white": r"white", "black": r"black",
    "pink": r"pink", "yellow": r"yellow", "purple": r"purple", "orange": r"orange",
    "gray": r"gr[ae]y", "beige": r"beige", "brown": r"brown",
    "sleeveless": r"sleeveless|without sleeves|no sleeves",
    "long sleeves": r"long[- ]sleeve(?:d|s)?",
    "short sleeves": r"short[- ]sleeve(?:d|s)?",
    "floral": r"floral|flowers?", "striped": r"striped|stripes", "plaid": r"plaid|checked",
    "cropped": r"cropped|capri", "wide leg": r"wide[- ]leg(?:ged)?",
    "leather": r"leather", "denim": r"denim", "lace": r"lace",
}


def matches(pattern, text):
    return re.search(r"\b(?:" + pattern + r")\b", text, re.I) is not None


def attributes(query):
    categories = [key for key, pattern in CATEGORIES.items() if matches(pattern, query)]
    if len(categories) != 1 or re.search(r"\b(not|except|or)\b", query, re.I):
        return None, ()
    terms = tuple(key for key, pattern in ATTRIBUTES.items() if matches(pattern, query))
    for shade, base in (("olive", "green"), ("navy", "blue"), ("burgundy", "red")):
        if shade in terms:
            terms = tuple(term for term in terms if term != base)
    return categories[0], terms


@lru_cache(maxsize=32)
def matching_demo_rows(manifest, modified, category, terms):
    # Read train metadata only. The original photo gallery and experiment splits stay independent.
    with closing(sqlite3.connect(manifest.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT id, product_id, category3, text FROM records
                             WHERE split='train' AND category1=? ORDER BY id""", (category,))
        selected = {}
        patterns = [re.compile(r"\b(?:" + ATTRIBUTES[t] + r")\b", re.I) for t in terms]
        for row, product, title, caption in rows:
            description = f"{title} {caption}"
            if product not in selected and all(pattern.search(description) for pattern in patterns):
                selected[product] = row
                if len(selected) == 64:
                    break
    return list(selected.values())
