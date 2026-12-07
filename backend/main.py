from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import logging
import warnings
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from backend.config import DATASET, MAX_UPLOAD, MODEL_DIR, ROOT, RUNTIME
from backend.dataset import FashionDataset
from backend.comparison import comparison_example
from backend.storage import WardrobeStore
from ml.search import InvalidRefinement, ModelUnavailable, SearchService
from ml.translation import TranslationUnavailable


def create_app(runtime: Path = RUNTIME, dataset_dir: Path = DATASET):
    @asynccontextmanager
    async def lifespan(app):
        app.state.dataset = FashionDataset(dataset_dir)
        app.state.store = WardrobeStore(runtime)
        app.state.search = SearchService(MODEL_DIR, app.state.dataset, app.state.store,
                                         ROOT / "data/derived/demo-catalog.json",
                                         ROOT / "experiments/comparison-001/adapter.pt",
                                         runtime / "clip-features.npz")
        yield

    app = FastAPI(title="Умный гардероб", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                       allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Content-Type"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "dataset_rows": app.state.dataset.total, "model": app.state.search.status()}

    @app.get("/api/data")
    def data(offset: int = Query(0, ge=0), limit: int = Query(12, ge=1, le=48)):
        if not app.state.dataset.total:
            raise HTTPException(503, "Parquet-файлы не найдены в data/fashion200k")
        return app.state.dataset.page(offset, limit)

    @app.get("/api/data/{index}/image")
    def data_image(index: int):
        try:
            return Response(app.state.dataset.thumbnail(index), media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=3600"})
        except IndexError:
            raise HTTPException(404, "Запись не найдена")
        except (ValueError, OSError):
            raise HTTPException(422, "Не удалось прочитать изображение")

    @app.get("/api/wardrobe")
    def wardrobe():
        return {"items": app.state.store.list()}

    @app.get("/api/comparison")
    def comparison(case: Literal["gained", "lost", "both_hit", "both_missed"] = "gained"):
        try:
            return comparison_example(ROOT / "experiments/comparison-001", app.state.dataset, case)
        except (OSError, ValueError, IndexError, KeyError, StopIteration):
            raise HTTPException(503, "Не удалось прочитать результаты опыта или фотографии Fashion200K")

    @app.get("/api/similar/{origin}/{item_id}")
    def similar(origin: Literal["wardrobe", "demo"], item_id: str,
                source: Literal["wardrobe", "demo"], limit: int = Query(12, ge=1, le=48),
                refinement: str = Query("", max_length=500),
                model: Literal["original", "adapted"] = "original"):
        try:
            if origin == "wardrobe":
                query_id = item_id
                card = app.state.store.get(query_id)
                reference_name = card["name"]
                category = {"Платья": "dresses", "Верх": "tops", "Брюки": "pants", "Юбки": "skirts",
                            "Верхняя одежда": "jackets"}.get(card["category"])
                with Image.open(app.state.store.path(query_id)) as stored:
                    image = stored.convert("RGB")
            else:
                query_id = int(item_id)
                image = app.state.dataset.image(query_id)
                category = app.state.dataset.row(query_id)["category1"]
                reference_name = app.state.dataset.row(query_id)["category3"]
        except (KeyError, IndexError, ValueError, FileNotFoundError):
            raise HTTPException(404, "Исходная вещь или её фотография не найдена")
        except OSError:
            raise HTTPException(422, "Не удалось прочитать фотографию вещи")
        try:
            return app.state.search.search(source, refinement.strip() or None, image, limit,
                                           exclude_id=query_id if origin == source else None,
                                           reference_category=category, model=model, reference_name=reference_name)
        except (InvalidRefinement, ValueError) as exc:
            raise HTTPException(422, str(exc))
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc))

    @app.post("/api/suggest")
    def suggest(image: UploadFile = File(...)):
        photo = read_upload(image)
        try:
            return app.state.search.suggest(photo)
        except ModelUnavailable as exc:
            raise HTTPException(503, str(exc))
        except Exception:
            logging.exception("CLIP suggestion failed")
            raise HTTPException(503, "Не удалось определить вещь автоматически. Заполните поля вручную.")

    @app.post("/api/wardrobe", status_code=201)
    def add(name: str = Form(..., min_length=1, max_length=120),
            category: str = Form(..., min_length=1, max_length=80), image: UploadFile = File(...)):
        name, category = validate_fields(name, category)
        return app.state.store.add(name, category, read_upload(image))

    @app.patch("/api/wardrobe/{item_id}")
    def edit(item_id: str, fields: ItemEdit):
        name, category = validate_fields(fields.name, fields.category)
        try:
            return app.state.store.update(item_id, name, category)
        except KeyError:
            raise HTTPException(404, "Вещь не найдена")

    @app.delete("/api/wardrobe/{item_id}", status_code=204)
    def delete(item_id: str):
        try:
            app.state.store.delete(item_id)
        except KeyError:
            raise HTTPException(404, "Вещь не найдена")

    @app.get("/api/wardrobe/{item_id}/image")
    def photo(item_id: str):
        try:
            return FileResponse(app.state.store.path(item_id), media_type="image/jpeg")
        except KeyError:
            raise HTTPException(404, "Вещь не найдена")

    @app.post("/api/search")
    def search(source: str = Form(...), text: str | None = Form(None),
               image: UploadFile | None = File(None), limit: int = Form(12, ge=1, le=48),
               model: Literal["original", "adapted"] = Form("original")):
        if source not in ("wardrobe", "demo"):
            raise HTTPException(422, "Выберите свой гардероб или демонстрационный каталог")
        text = (text or "").strip()
        if not text and not image:
            raise HTTPException(422, "Введите описание или загрузите одно фото")
        if len(text) > 500:
            raise HTTPException(422, "Описание должно быть короче 500 символов")
        if model == "adapted" and text and not image:
            raise HTTPException(422, "Дообученные проекции применяются только к поиску по фотографии")
        photo = read_upload(image) if image else None
        try:
            return app.state.search.search(source, text, photo, limit, model=model)
        except InvalidRefinement as exc:
            raise HTTPException(422, str(exc))
        except (ModelUnavailable, TranslationUnavailable) as exc:
            raise HTTPException(503, str(exc))
        except Exception:
            logging.exception("CLIP search failed")
            raise HTTPException(503, "Ошибка нейросетевого поиска. Проверьте журнал сервера.")

    return app


class ItemEdit(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)


def validate_fields(name, category):
    if not name.strip() or not category.strip():
        raise HTTPException(422, "Название и категория не должны быть пустыми")
    return name.strip(), category.strip()


def read_upload(upload: UploadFile) -> Image.Image:
    raw = upload.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, "Максимальный размер фотографии — 10 МБ")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as probe:
                if probe.format not in ("JPEG", "PNG", "WEBP") or probe.width * probe.height > 20_000_000:
                    raise ValueError("unsupported image")
                probe.verify()
            with Image.open(BytesIO(raw)) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning):
        raise HTTPException(422, "Нужна корректная фотография JPEG, PNG или WebP до 20 мегапикселей")


app = create_app()
