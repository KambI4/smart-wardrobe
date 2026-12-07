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
from ml.adapter import ImageAdapter
from ml.feature_cache import FeatureCache
from ml import suggest as zero_shot


MATCH_THRESHOLD = .30
METHODS = {"original": "CLIP ViT-B/32 · исходные веса",
           "adapted": "CLIP ViT-B/32 · дообученные проекции"}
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
    def __init__(self, model_dir: Path, dataset, store, catalog_path: Path, adapter_path: Path | None = None,
                 features_path: Path | None = None):
        self.model_dir, self.dataset, self.store = model_dir, dataset, store
        self.catalog_path = catalog_path
        self.adapter_path = adapter_path
        self.adapter = None
        self.prompt_cache = {}
        self.encoder = None
        self.visual_checks = None
        self.translator = LocalTranslator()
        self.features = FeatureCache(features_path)
        self.lock = Lock()

    def status(self):
        ready = (self.model_dir / "pytorch_model.bin").exists() or (self.model_dir / "model.safetensors").exists()
        return {"available": ready, "loaded": self.encoder is not None,
                "name": "CLIP ViT-B/32 · исходные веса", "language": "en", "query_languages": ["ru", "en"],
                "catalog_ready": self.catalog_path.exists(), "fine_tuned": False,
                "adapted_available": bool(self.adapter_path and self.adapter_path.exists())}

    def _ensure_encoder(self):
        if not self.status()["available"]:
            raise ModelUnavailable("Веса CLIP отсутствуют. Выполните scripts/download_model.py.")
        if self.encoder is None:
            try:
                self.encoder = ClipEncoder(self.model_dir)
            except (OSError, ImportError) as exc:
                raise ModelUnavailable("Не удалось загрузить локальную модель CLIP.") from exc

    def _ensure_adapter(self):
        if self.adapter is None:
            if not (self.adapter_path and self.adapter_path.exists()):
                raise ModelUnavailable("Дообученные проекции не найдены в experiments/comparison-001.")
            try:
                self.adapter = ImageAdapter(self.adapter_path)
            except (OSError, RuntimeError, KeyError, ValueError) as exc:
                raise ModelUnavailable("Не удалось загрузить дообученные проекции.") from exc
        return self.adapter

    def _texts(self, prompts):
        key = tuple(prompts)
        if key not in self.prompt_cache:
            self.prompt_cache[key] = self.encoder.texts(list(prompts))
        return self.prompt_cache[key]

    def _photo(self, source, item_id):
        if source == "demo":
            return self.dataset.image(item_id)
        with Image.open(self.store.path(item_id)) as photo:
            return photo.convert("RGB")

    def _item_features(self, source, items, with_shape):
        """CLIP, colour and (for photo + text) grayscale-shape features, computed once per photo."""
        cache = self.features
        fields = ("clip", "colour", "shape") if with_shape else ("clip", "colour")
        todo = [i["id"] for i in items if any(cache.get(f, source, i["id"]) is None for f in fields)]
        for start in range(0, len(todo), 8):
            batch = todo[start:start + 8]
            photos = [self._photo(source, item_id) for item_id in batch]
            need = [n for n, item_id in enumerate(batch) if cache.get("clip", source, item_id) is None]
            if need:
                for n, vector in zip(need, self.encoder.images([photos[n] for n in need])):
                    cache.put("clip", source, batch[n], vector)
            for item_id, photo in zip(batch, photos):
                if cache.get("colour", source, item_id) is None:
                    cache.put("colour", source, item_id, [*fabric_scores(photo), gray_outerwear_score(photo)])
            if with_shape:
                need = [n for n, item_id in enumerate(batch) if cache.get("shape", source, item_id) is None]
                if need:
                    gray = [photos[n].convert("L").convert("RGB") for n in need]
                    for n, vector in zip(need, self.encoder.images(gray)):
                        cache.put("shape", source, batch[n], vector)
        if todo:
            cache.save()
        def stack(field):
            return np.stack([cache.get(field, source, i["id"]) for i in items])
        return stack("clip"), stack("colour"), stack("shape") if with_shape else None

    def cached_embedding(self, source, item_id):
        """Original CLIP image vector of a photo already ranked by search(), for evaluation scripts."""
        return self.features.get("clip", source, item_id)

    def suggest(self, image: Image.Image):
        """Zero-shot category, colour and name for a new wardrobe photo."""
        with self.lock:
            self._ensure_encoder()
            vector = self.encoder.images([image])[0]
            garments = self._texts(zero_shot.garment_prompts())
            return zero_shot.suggest(vector, garments, lambda g: self._texts(zero_shot.colour_prompts(g)))

    def search(self, source: str, text: str | None, image: Image.Image | None, limit: int,
               exclude_id: str | int | None = None, reference_category=None, model: str = "original", reference_name=""):
        if model not in METHODS:
            raise ValueError("Неизвестная модель поиска")
        if model == "adapted" and text and image is None:
            # Selected on validation in experiments/text-001: original CLIP serves text queries.
            raise ValueError("Дообученные проекции применяются только к поиску по фотографии")
        with self.lock:
            self._ensure_encoder()
            combined = image is not None and bool(text)
            model_note = None
            if model == "adapted" and combined:
                # Text refinement is scored in the original image-text space.
                model = "original"
                model_note = "Уточнение текстом ранжируется исходной CLIP; дообученные проекции применяются только к поиску по одной фотографии."
            adapter = self._ensure_adapter() if model == "adapted" else None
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
            identity_prompt = None
            if source == "demo":
                if not self.catalog_path.exists():
                    raise ModelUnavailable("Демонстрационный каталог ещё не подготовлен.")
                ids = json.loads(self.catalog_path.read_text(encoding="utf-8"))["ids"]
                category, terms = attributes(english) if english else (None, ())
                note = None
                if image is not None and not combined and reference_category in NOUNS:
                    ids = [i for i in ids if self.dataset.row(i)["category1"] == reference_category]
                    manifest = self.catalog_path.with_name("manifest.sqlite3").resolve()
                    subcategory = None
                    name = reference_name.lower().replace("ё", "е")
                    if isinstance(exclude_id, int):
                        ref = self.dataset.row(exclude_id)
                        subcategory = ref["category2"]
                        reference_product = ref["item_ID"].rsplit("_", 1)[0]
                    elif reference_category == "tops":
                        for stem, label in (("футболк", "t-shirts"), ("блузк", "blouses"),
                                            ("рубашк", "shirts"), ("майк", "sleeveless and tank tops")):
                            if matches(stem + r"\w*", name):
                                subcategory = label
                                break
                    if subcategory and manifest.exists():
                        colours_in_name = [colour for colour, forms in zero_shot.COLOURS
                                           if colour in ATTRIBUTES and (matches(ATTRIBUTES[colour], name) or
                                               any(matches(form.lower().replace("ё", "е"), name) for form in forms))]
                        terms = tuple(colours_in_name) if len(colours_in_name) == 1 else ()
                        def shortlist(wanted):
                            return matching_demo_rows(manifest, manifest.stat().st_mtime_ns, reference_category,
                                                      wanted, required_subtype=subcategory, limit=96)
                        ids = shortlist(terms) or shortlist(()) or ids
                        if terms:
                            identity_prompt = f"a photo of a {terms[0]} {subcategory}"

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
                items = [self.dataset.metadata(i) for i in ids]
            else:
                note = None
                items = self.store.list()
            if not items:
                return {"items": [], "source": source, "method": METHODS[model], "model": model, "catalog_size": 0}
            embeddings, colours, shape_vectors = self._item_features(source, items, combined)
            query = self.encoder.texts([english]) if text else self.encoder.images([image])
            if adapter is not None:
                visual_scores = adapter(embeddings) @ adapter(query)[0]
            else:
                visual_scores = embeddings @ query[0]
            scores = visual_scores.copy()
            if identity_prompt:
                scores += .65 * (embeddings @ self._texts([identity_prompt])[0])
            if combined:
                gray_reference = self.encoder.images([image.convert("L").convert("RGB")])[0]
                scores += .52 * (shape_vectors @ gray_reference) + .08 * (embeddings @ reference_vector)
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
                    "method": METHODS[model], "model": model, "catalog_size": len(candidates),
                    "translation": english if english != text else None,
                    "search_note": " ".join(n.strip() for n in (note, model_note) if n) or None,
                    "ranking": "photo_text" if combined else "clip_colour" if shade or gray_jacket else "clip"}
