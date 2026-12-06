"""Zero-shot CLIP suggestion of a wardrobe category and a Russian name for an uploaded photo.

Prompts are compared with the photo; scores are turned into shares with CLIP's own
temperature (logit scale 100). The shares are a ranking aid, not a calibrated probability.
"""
import numpy as np

# English prompt noun, short noun for colour prompts, Russian noun, grammatical gender, category.
GARMENTS = [
    ("dress", "dress", "платье", "n", "Платья"),
    ("skirt", "skirt", "юбка", "f", "Юбки"),
    ("pair of trousers", "trousers", "брюки", "pl", "Брюки"),
    ("pair of jeans", "jeans", "джинсы", "pl", "Брюки"),
    ("pair of shorts", "shorts", "шорты", "pl", "Брюки"),
    ("t-shirt", "t-shirt", "футболка", "f", "Верх"),
    ("shirt", "shirt", "рубашка", "f", "Верх"),
    ("blouse", "blouse", "блузка", "f", "Верх"),
    ("sweater", "sweater", "свитер", "m", "Верх"),
    ("hoodie", "hoodie", "худи", "n", "Верх"),
    ("jacket", "jacket", "куртка", "f", "Верхняя одежда"),
    ("coat", "coat", "пальто", "n", "Верхняя одежда"),
    ("blazer", "blazer", "пиджак", "m", "Верхняя одежда"),
    ("pair of sneakers", "sneakers", "кроссовки", "pl", "Обувь"),
    ("pair of shoes", "shoes", "туфли", "pl", "Обувь"),
    ("pair of boots", "boots", "ботинки", "pl", "Обувь"),
    ("handbag", "handbag", "сумка", "f", "Аксессуары"),
    ("hat", "hat", "шапка", "f", "Аксессуары"),
    ("scarf", "scarf", "шарф", "m", "Аксессуары"),
    ("belt", "belt", "ремень", "m", "Аксессуары"),
]
GENDERS = ("m", "f", "n", "pl")


def _hard(stem):
    return stem + "ый", stem + "ая", stem + "ое", stem + "ые"


COLOURS = [
    ("black", _hard("чёрн")), ("white", _hard("бел")), ("gray", _hard("сер")),
    ("beige", _hard("бежев")), ("brown", _hard("коричнев")), ("red", _hard("красн")),
    ("burgundy", _hard("бордов")), ("pink", _hard("розов")), ("orange", _hard("оранжев")),
    ("yellow", _hard("жёлт")), ("green", _hard("зелён")), ("olive", _hard("оливков")),
    ("blue", ("синий", "синяя", "синее", "синие")),
    ("light blue", ("голубой", "голубая", "голубое", "голубые")),
    ("navy", ("тёмно-синий", "тёмно-синяя", "тёмно-синее", "тёмно-синие")),
    ("purple", _hard("фиолетов")), ("multicoloured", _hard("разноцветн")),
]
# Below this share the colour is not put into the suggested name.
COLOUR_THRESHOLD = .35
LOGIT_SCALE = 100.


def garment_prompts():
    return [f"a photo of a {prompt}" for prompt, *_ in GARMENTS]


def colour_prompts(garment):
    _, short, _, gender, _ = garment
    def article(colour):
        return "" if gender == "pl" else ("an " if colour[0] in "aeiou" else "a ")
    return [f"a photo of {article(colour)}{colour} {short}" for colour, _ in COLOURS]


def shares(image_vector, text_vectors):
    logits = LOGIT_SCALE * (text_vectors @ image_vector)
    weights = np.exp(logits - logits.max())
    return weights / weights.sum()


def russian_name(noun, gender, colour_forms=None):
    words = ([colour_forms[GENDERS.index(gender)]] if colour_forms else []) + [noun]
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def suggest(image_vector, garment_vectors, colour_vectors_for):
    """image_vector: (d,), garment_vectors: (len(GARMENTS), d), colour_vectors_for(garment) -> (len(COLOURS), d)."""
    garment_share = shares(image_vector, garment_vectors)
    by_category = {}
    for share, garment in zip(garment_share, GARMENTS):
        by_category[garment[4]] = by_category.get(garment[4], 0.) + float(share)
    category = max(by_category, key=lambda key: (by_category[key], key))
    index = max((i for i, g in enumerate(GARMENTS) if g[4] == category), key=lambda i: garment_share[i])
    garment = GARMENTS[index]
    colour_share = shares(image_vector, colour_vectors_for(garment))
    best = int(np.argmax(colour_share))
    colour, forms = COLOURS[best]
    confident = float(colour_share[best]) >= COLOUR_THRESHOLD
    return {
        "category": category,
        "category_confidence": round(by_category[category], 3),
        "garment": garment[0],
        "colour": colour if confident else None,
        "colour_confidence": round(float(colour_share[best]), 3),
        "name": russian_name(garment[2], garment[3], forms if confident else None),
    }
