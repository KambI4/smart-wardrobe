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
    "tops": r"tops?|blouses?|shirts?|sweaters?|cardigans?|tank tops?|t-shirts?",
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
    "floral": r"floral|flowers?", "striped": r"striped|stripes?|pinstriped", "plaid": r"plaid|checked|checkered|tartan",
    "cropped": r"cropped|capri", "wide leg": r"wide[- ]leg(?:ged)?",
    "leather": r"leather", "denim": r"denim|jean", "lace": r"lace",
}

# Translate short catalogue descriptions as units. Free-form sentences still
# use the local translator, including sentences containing a negation.
RUSSIAN_PHRASES = {
    r"без рукавов": "sleeveless", r"с длинным рукавом": "long sleeve",
    r"с коротким рукавом": "short sleeve", r"в полоску": "striped",
    r"в клетку": "plaid", r"в цветочек": "floral",
    r"темно-син\w*": "navy", r"оливков\w*": "olive", r"бордов\w*": "burgundy",
    r"черн\w*": "black", r"бел\w*": "white", r"сер(?:ый|ая|ое|ые)": "gray",
    r"син(?:ий|яя|ее|ие)": "blue", r"голуб\w*": "light blue",
    r"розов\w*": "pink", r"желт\w*": "yellow", r"красн\w*": "red",
    r"зелен\w*": "green", r"коричнев\w*": "brown", r"широк\w*": "wide leg",
    r"укороченн\w*": "cropped", r"джинсов\w*": "denim",
    r"кожан\w*": "leather", r"кружевн\w*": "lace",
    r"платье": "dress", r"юбка": "skirt", r"блузка": "blouse",
    r"брюки": "pants", r"куртка": "jacket", r"футболка": "t-shirt",
    r"свитер": "sweater", r"джинсы": "jeans", r"топ": "top", r"майка": "tank top", r"кардиган": "cardigan", r"жакет": "blazer", r"рубашка": "shirt",
}


def catalogue_english(text):
    if not re.fullmatch(r"[а-яёА-ЯЁ\s-]+", text):
        return None
    words = " ".join(text.lower().replace("ё", "е").split())
    for pattern, replacement in RUSSIAN_PHRASES.items():
        words = re.sub(r"\b(?:" + pattern + r")\b", replacement, words)
    return None if re.search("[а-я]", words) else words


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


# Properties of the reference that may survive a requested colour or sleeve change.
CUTS = (
    "pencil", "pleated", "flared", "peplum", "cargo", "cropped", "midi", "maxi", "mini",
    "blazer", "shirt dress", "straight", "slouchy", "fitted", "wrap", "military", "bomber",
    "double.breasted", "single.breasted", "sport coat", "lapel", "boxy", "oversized",
    "a.line", "wide.leg", "skinny", "drawstring", "tapered", "button.down", "ruffle[ds]?",
    "collar", "square neckline", "v.neck", "keyhole", "shift", "sheath", "tunic",
    "lace", "denim", "striped?", "plaid", "floral", "knee.length", "loose fit",
)
SLEEVE_CUES = ("sleeveless", "long.sleeves?", "short.sleeves?", "spaghetti straps?")


def reference_cues(reference, terms):
    title = reference["category3"] or ""
    # Later sentences can describe other pieces worn by the model.
    caption = ". ".join((reference["text"] or "").split(". ")[:2])
    patterns = CUTS if {"sleeveless", "long sleeves", "short sleeves"}.intersection(terms) else CUTS + SLEEVE_CUES
    return tuple(p for p in patterns if matches(p, title + " " + caption))

@lru_cache(maxsize=32)
def matching_demo_rows(manifest, modified, category, terms, subtype=None, style=(), limit=64, required_subtype=None):
    # Read train metadata only. The original photo gallery and experiment splits stay independent.
    with closing(sqlite3.connect(manifest.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT id, product_id, category2, category3, text FROM records
                             WHERE split='train' AND category1=? ORDER BY id""", (category,))
        selected = {}
        patterns = [re.compile(r"\b(?:" + ATTRIBUTES[t] + r")\b", re.I) for t in terms]
        for row, product, subcategory, title, caption in rows:
            if required_subtype and subcategory != required_subtype:
                continue
            description = f"{title} {caption}"
            if all(pattern.search(description) for pattern in patterns):
                evidence = sum(bool(p.search(title)) + bool(p.search(caption)) for p in patterns)
                main_description = title + " " + ". ".join(caption.split(". ")[:2])
                style_hits = sum(matches(pattern, main_description) for pattern in style)
                candidate = (-(style_hits + int(subtype == subcategory)), -evidence, row)
                if product not in selected or candidate < selected[product]:
                    selected[product] = candidate
    return [entry[-1] for entry in sorted(selected.values())[:limit]]
