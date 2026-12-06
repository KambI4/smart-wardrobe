from threading import Lock
from pathlib import Path
import json
import re
import numpy as np
from PIL import Image
from ml.encoders import ClipEncoder
from ml.translation import LocalTranslator
from ml.visual_checks import NOUNS, VisualChecks, weak_features
from ml.attributes import ATTRIBUTES, attributes, catalogue_english, matches, matching_demo_rows, reference_cues
from ml.shades import SHADES, fabric_scores, gray_outerwear_score, requested_shade


MATCH_THRESHOLD = .30
FEATURE_LABELS = dict(zip(
    "olive burgundy navy green blue red white black pink yellow purple orange gray beige brown sleeveless".split(),
    "оливковый бордовый тёмно-синий зелёный синий красный белый чёрный розовый жёлтый фиолетовый оранжевый серый бежевый коричневый без-рукавов".split(),
))
FEATURE_LABELS.update({"jeans": "джинсы", "blouse": "блузка", "sweater": "свитер", "t-shirt": "футболка", "long sleeves": "длинные рукава", "short sleeves": "короткие рукава",
                       "sleeveless": "без рукавов", "floral": "цветочный рисунок", "striped": "полоска",
                       "plaid": "клетка", "cropped": "укороченный крой", "wide leg": "широкие штанины",
                       "leather": "кожа", "denim": "деним", "lace": "кружево"})


class InvalidRefinement(ValueError):
    pass


def refinement_terms(text):
    phrase = re.sub(r"^(?:так(?:ой|ая|ое|ие) же,?\s*(?:но\s*)?|но\s+)", "", text.strip().lower())
    phrase = re.sub(r"\s+и\s+", " ", phrase)
    english = catalogue_english(phrase) or phrase
    supported = ("olive burgundy navy green blue red white black pink yellow purple orange gray beige brown".split()
                 + ["sleeveless", "long sleeves", "short sleeves"])
    terms = [f for f in supported if matches(ATTRIBUTES[f], english)]
    remaining = english
    for term in terms:
        remaining = re.sub(r"\b(?:" + ATTRIBUTES[term] + r")\b", "", remaining)
    sleeves = {"sleeveless", "long sleeves", "short sleeves"}
    if (not terms or remaining.strip(" ,.") or len(set(terms) & sleeves) > 1
            or len(set(terms) - sleeves) > 1):
        raise InvalidRefinement("Укажите один цвет и/или длину рукава, например «бордовое без рукавов».")
    return terms


class ModelUnavailable(Exception):
    pass


class SearchService:
    def __init__(self, model_dir: Path, dataset, store, catalog_path: Path):
        self.model_dir, self.dataset, self.store = model_dir, dataset, store
        self.catalog_path = catalog_path
        self.encoder = None
        self.visual_checks = None
        self.translator = LocalTranslator()
        self.cache = {}
        self.shape_key = None
        self.shape_vectors = None
        self.lock = Lock()

    def status(self):
        ready = (self.model_dir / "pytorch_model.bin").exists() or (self.model_dir / "model.safetensors").exists()
        return {"available": ready, "loaded": self.encoder is not None,
                "name": "CLIP ViT-B/32 · исходные веса", "language": "en", "query_languages": ["ru", "en"],
                "catalog_ready": self.catalog_path.exists(), "fine_tuned": False}

    def search(self, source: str, text: str | None, image: Image.Image | None, limit: int,
               exclude_id: str | int | None = None, reference_category=None):
        with self.lock:
            if not self.status()["available"]:
                raise ModelUnavailable("Веса CLIP отсутствуют. Выполните scripts/download_model.py.")
            if self.encoder is None:
                try:
                    self.encoder = ClipEncoder(self.model_dir)
                except (OSError, ImportError) as exc:
                    raise ModelUnavailable("Не удалось загрузить локальную модель CLIP.") from exc
            combined = image is not None and bool(text)
            reference_vector = None
            if combined:
                terms = refinement_terms(text)
                reference_vector = self.encoder.images([image])[0]
                if reference_category not in NOUNS:
                    types = self.encoder.texts([f"a photo of a {noun}" for noun in NOUNS.values()])
                    reference_category = list(NOUNS)[int(np.argmax(types @ reference_vector))]
                english = " ".join([*terms, NOUNS[reference_category]])
            else:
                english = (catalogue_english(text) or self.translator.english(text)) if text else None
            reference_product = None
            if source == "demo":
                if not self.catalog_path.exists():
                    raise ModelUnavailable("Демонстрационный каталог ещё не подготовлен.")
                ids = json.loads(self.catalog_path.read_text(encoding="utf-8"))["ids"]
                category, terms = attributes(english) if english else (None, ())
                note = None
                if category:
                    manifest = self.catalog_path.with_name("manifest.sqlite3").resolve()
                    subtype, style = None, ()
                    if combined and isinstance(exclude_id, int):
                        reference = self.dataset.row(exclude_id)
                        reference_product = reference["item_ID"].rsplit("_", 1)[0]
                        subtype = reference["category2"]
                        style = reference_cues(reference, terms)
                    matched = matching_demo_rows(manifest, manifest.stat().st_mtime_ns, category, terms, subtype, style, 192 if combined else 64) if terms and manifest.exists() else []
                    if matched:
                        ids = matched
                        note = "Поиск по Fashion200K. Признаки в описании: " + ", ".join(terms) + ". Порядок определён по фотографии."
                    else:
                        ids = [i for i in ids if self.dataset.row(i)["category1"] == category]
                        note = ("Все заданные признаки не подтверждены описаниями. Показаны ближайшие вещи выбранного типа."
                                if terms else "Показаны вещи запрошенного типа.")
                key = ("demo", tuple(ids))
                items = [self.dataset.metadata(i) for i in ids]
            else:
                note = None
                items = self.store.list()
                key = ("wardrobe", tuple(i["id"] for i in items))
            if not items:
                return {"items": [], "source": source, "method": "CLIP ViT-B/32", "catalog_size": 0}
            need_shape = combined and self.shape_key != key
            if key not in self.cache or need_shape:
                shape_parts = []
                parts = []
                colours = []
                for start in range(0, len(items), 8):
                    batch = items[start:start + 8]
                    if source == "demo":
                        images = [self.dataset.image(i["id"]) for i in batch]
                    else:
                        images = []
                        for i in batch:
                            with Image.open(self.store.path(i["id"])) as photo:
                                images.append(photo.convert("RGB"))
                    if need_shape:
                        shape_parts.append(self.encoder.images([photo.convert("L").convert("RGB") for photo in images]))
                    if key in self.cache:
                        continue
                    parts.append(self.encoder.images(images))
                    colours.extend([*fabric_scores(photo), gray_outerwear_score(photo)] for photo in images)
                if need_shape:
                    self.shape_key = key
                    self.shape_vectors = np.concatenate(shape_parts)
                if parts:
                    if len(self.cache) >= 2:
                        self.cache.clear()
                    self.cache[key] = np.concatenate(parts), np.asarray(colours)
            query = self.encoder.texts([english]) if text else self.encoder.images([image])
            embeddings, colours = self.cache[key]
            visual_scores = embeddings @ query[0]
            scores = visual_scores.copy()
            if combined:
                gray_reference = self.encoder.images([image.convert("L").convert("RGB")])[0]
                scores += .52 * (self.shape_vectors @ gray_reference) + .08 * (embeddings @ reference_vector)
                if self.visual_checks is None:
                    self.visual_checks = VisualChecks(self.encoder)
                margins = self.visual_checks.margins(embeddings, reference_category, terms, english)
                if margins:
                    scores += 1.3 * np.minimum.reduce(list(margins.values()))
            shade = requested_shade(english)
            gray_jacket = False
            if english:
                garment, features = attributes(english)
                if garment == "jackets" and "gray" in features and len(set(features) & {
                        "gray", "white", "black", "blue", "green", "red", "pink", "yellow",
                        "purple", "orange", "beige", "brown", *SHADES}) == 1:
                    gray_jacket = True
                    scores += .14 * colours[:, -1]
                    if source == "demo":
                        for index, item in enumerate(items):
                            title = item["category3"] or ""
                            if all(matches(ATTRIBUTES[f], title) for f in features):
                                scores[index] += .09
                    note = (note or "") + " Учтён цвет боковых частей куртки."
            if shade:
                # Keep CLIP in charge of garment details; colour breaks close matches.
                scores = scores + .085 * colours[:, SHADES.index(shade)]
                note = (note + " " if note else "") + "При сортировке учтён оттенок ткани на фото."
            scores = scores.tolist()
            candidates = [i for i, item in enumerate(items) if item["id"] != exclude_id and
                          (reference_product is None or item["item_ID"].rsplit("_", 1)[0] != reference_product)]
            order = sorted(candidates, key=lambda i: (-scores[i], str(items[i]["id"])))[:limit]
            margins = {}
            if not combined and source == "demo" and english and garment and features and order:
                if self.visual_checks is None:
                    self.visual_checks = VisualChecks(self.encoder)
                margins = self.visual_checks.margins(embeddings[order], garment, features, english)
            results = []
            for position, i in enumerate(order):
                item = {**items[i], "score": scores[i]}
                if not combined and source == "demo" and english and garment and features:
                    description = " ".join(item.get(field) or "" for field in ("category2", "category3", "text"))
                    missing = [f for f in features if not matches(ATTRIBUTES[f], description)]
                    item["visual_similarity"] = float(visual_scores[i])
                    confidence_score = float(visual_scores[i])
                    if gray_jacket:
                        confidence_score += .03 * colours[i, -1]
                    weak = weak_features(margins, position, item)
                    item["match_group"] = "strong" if not missing and not weak and confidence_score >= MATCH_THRESHOLD else "similar"
                    if item["match_group"] == "similar":
                        item["match_reason"] = ("В описании не подтверждено: " + ", ".join(FEATURE_LABELS.get(f, f) for f in missing)
                                                if missing else "На фото неоднозначно: " + ", ".join(FEATURE_LABELS.get(f, f) for f in weak)
                                                if weak else "Сходство фотографии с запросом ниже порога.")
                results.append(item)
            return {"items": results, "source": source,
                    "method": "CLIP ViT-B/32 · исходные веса", "catalog_size": len(candidates),
                    "translation": english if english != text else None, "search_note": note,
                    "ranking": "photo_text" if combined else "clip_colour" if shade or gray_jacket else "clip"}
