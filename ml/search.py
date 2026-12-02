from threading import Lock
from pathlib import Path
import json
import numpy as np
from PIL import Image
from ml.encoders import ClipEncoder
from ml.translation import LocalTranslator
from ml.attributes import attributes, matching_demo_rows
from ml.shades import SHADES, fabric_scores, requested_shade


class ModelUnavailable(Exception):
    pass


class SearchService:
    def __init__(self, model_dir: Path, dataset, store, catalog_path: Path):
        self.model_dir, self.dataset, self.store = model_dir, dataset, store
        self.catalog_path = catalog_path
        self.encoder = None
        self.translator = LocalTranslator()
        self.cache = {}
        self.lock = Lock()

    def status(self):
        ready = (self.model_dir / "pytorch_model.bin").exists() or (self.model_dir / "model.safetensors").exists()
        return {"available": ready, "loaded": self.encoder is not None,
                "name": "CLIP ViT-B/32 · исходные веса", "language": "en", "query_languages": ["ru", "en"],
                "catalog_ready": self.catalog_path.exists(), "fine_tuned": False}

    def search(self, source: str, text: str | None, image: Image.Image | None, limit: int,
               exclude_id: str | int | None = None):
        with self.lock:
            if not self.status()["available"]:
                raise ModelUnavailable("Веса CLIP отсутствуют. Выполните scripts/download_model.py.")
            if self.encoder is None:
                try:
                    self.encoder = ClipEncoder(self.model_dir)
                except (OSError, ImportError) as exc:
                    raise ModelUnavailable("Не удалось загрузить локальную модель CLIP.") from exc
            if source == "demo":
                if not self.catalog_path.exists():
                    raise ModelUnavailable("Демонстрационный каталог ещё не подготовлен.")
                ids = json.loads(self.catalog_path.read_text(encoding="utf-8"))["ids"]
                english = self.translator.english(text) if text else None
                category, terms = attributes(english) if english else (None, ())
                note = None
                if category:
                    manifest = self.catalog_path.with_name("manifest.sqlite3").resolve()
                    matched = matching_demo_rows(manifest, manifest.stat().st_mtime_ns, category, terms) if terms and manifest.exists() else []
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
                english = self.translator.english(text) if text else None
                note = None
                items = self.store.list()
                key = ("wardrobe", tuple(i["id"] for i in items))
            if not items:
                return {"items": [], "source": source, "method": "CLIP ViT-B/32", "catalog_size": 0}
            if key not in self.cache:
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
                    parts.append(self.encoder.images(images))
                    colours.extend(fabric_scores(photo) for photo in images)
                if len(self.cache) >= 2:
                    self.cache.clear()
                self.cache[key] = np.concatenate(parts), np.asarray(colours)
            query = self.encoder.texts([english]) if text else self.encoder.images([image])
            embeddings, colours = self.cache[key]
            scores = embeddings @ query[0]
            shade = requested_shade(english)
            if shade:
                # Keep CLIP in charge of garment details; colour breaks close matches.
                scores = scores + .085 * colours[:, SHADES.index(shade)]
                note = (note + " " if note else "") + "При сортировке учтён оттенок ткани на фото."
            scores = scores.tolist()
            candidates = [i for i, item in enumerate(items) if item["id"] != exclude_id]
            order = sorted(candidates, key=lambda i: (-scores[i], str(items[i]["id"])))[:limit]
            return {"items": [{**items[i], "score": scores[i]} for i in order], "source": source,
                    "method": "CLIP ViT-B/32 · исходные веса", "catalog_size": len(candidates),
                    "translation": english if english != text else None, "search_note": note,
                    "ranking": "clip_colour" if shade else "clip"}
