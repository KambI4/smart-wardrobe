from io import BytesIO

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import ROOT
from backend.main import create_app
from ml import suggest as zero_shot
from ml.adapter import ImageAdapter
from ml.encoders import MODEL_ID, REVISION, ColorHistogramEncoder
from ml.metrics import identity_retrieval
from ml.training import ProjectionAdapters, ProjectionTrainer

EXPERIMENT = ROOT / "experiments/comparison-001"


def png(colour="green"):
    stream = BytesIO()
    Image.new("RGB", (12, 16), colour).save(stream, "PNG")
    return stream.getvalue()


def test_app_adapter_reproduces_saved_test_recall():
    """The numpy projection used by the app must give the reported 82.0% on the sealed test features."""
    features = np.load(EXPERIMENT / "test-features.npz")
    adapter = ImageAdapter(EXPERIMENT / "adapter.pt")
    original = identity_retrieval(features["images"], features["products"], features["ids"])
    adapted = identity_retrieval(adapter(features["images"]), features["products"], features["ids"])
    assert original["recall_at_5"] == pytest.approx(110 / 150)
    assert adapted["recall_at_5"] == pytest.approx(123 / 150)
    model, _ = ProjectionTrainer.load(EXPERIMENT / "adapter.pt")
    with torch.inference_mode():
        expected = model.images(torch.from_numpy(features["images"])).numpy()
    np.testing.assert_allclose(adapter(features["images"]), expected, atol=1e-5)


def test_adapter_rejects_other_backbone(tmp_path):
    ProjectionTrainer(ProjectionAdapters(4)).save(tmp_path / "a.pt", {"model_id": "other", "revision": "x"})
    with pytest.raises(ValueError):
        ImageAdapter(tmp_path / "a.pt")


def test_model_choice_in_api(tmp_path):
    with TestClient(create_app(tmp_path, tmp_path / "missing")) as client:
        service = client.app.state.search
        service.model_dir = tmp_path
        (tmp_path / "model.safetensors").touch()
        service.encoder = ColorHistogramEncoder()  # 48-dimensional vectors
        service.adapter_path = tmp_path / "adapter.pt"
        ProjectionTrainer(ProjectionAdapters(48)).save(service.adapter_path,
                                                       {"model_id": MODEL_ID, "revision": REVISION})
        ids = [client.post("/api/wardrobe", data={"name": n, "category": "Верх"},
                           files={"image": ("x.png", png(c), "image/png")}).json()["id"]
               for n, c in (("A", "green"), ("B", "red"))]
        base = f"/api/similar/wardrobe/{ids[0]}?source=wardrobe"
        original = client.get(base).json()
        adapted = client.get(base + "&model=adapted").json()
        assert original["model"] == "original" and adapted["model"] == "adapted"
        assert "дообученные" in adapted["method"]
        # Identity projections keep the order and scores of the original space.
        assert [i["id"] for i in adapted["items"]] == [i["id"] for i in original["items"]] == [ids[1]]
        assert adapted["items"][0]["score"] == pytest.approx(original["items"][0]["score"], abs=1e-6)
        assert client.get(base + "&model=unknown").status_code == 422
        photo = {"image": ("q.png", png(), "image/png")}
        assert client.post("/api/search", data={"source": "wardrobe", "model": "adapted"}, files=photo).json()["model"] == "adapted"
        assert client.post("/api/search", data={"source": "wardrobe", "text": "dress", "model": "adapted"}).status_code == 422
        service.adapter, service.adapter_path = None, tmp_path / "absent.pt"
        assert client.get(base + "&model=adapted").status_code == 503


def test_russian_names_agree_in_gender():
    colours = dict(zero_shot.COLOURS)
    assert zero_shot.russian_name("юбка", "f", colours["black"]) == "Чёрная юбка"
    assert zero_shot.russian_name("платье", "n", colours["blue"]) == "Синее платье"
    assert zero_shot.russian_name("джинсы", "pl", colours["light blue"]) == "Голубые джинсы"
    assert zero_shot.russian_name("свитер", "m", colours["navy"]) == "Тёмно-синий свитер"
    assert zero_shot.russian_name("шарф", "m") == "Шарф"
    assert zero_shot.colour_prompts(zero_shot.GARMENTS[3])[0] == "a photo of black jeans"
    assert zero_shot.colour_prompts(zero_shot.GARMENTS[1])[-1] == "a photo of a multicoloured skirt"


class FakeClip:
    """Garment prompts are basis vectors 0..19, colour prompts 20..36."""
    dim = 64

    def __init__(self, image_axes):
        vector = np.zeros(self.dim, np.float32)
        vector[list(image_axes)] = 1
        self.vector = vector / np.linalg.norm(vector)

    def images(self, images):
        return self.vector[None]

    def texts(self, texts):
        start = 0 if texts == zero_shot.garment_prompts() else len(zero_shot.GARMENTS)
        return np.eye(self.dim, dtype=np.float32)[start:start + len(texts)]


def test_suggestion_pipeline():
    garments = np.eye(64)[:20]
    colours = lambda garment: np.eye(64)[20:37]
    skirt, black = 1, 20
    result = zero_shot.suggest(FakeClip([skirt, black]).vector, garments, colours)
    assert result["category"] == "Юбки" and result["name"] == "Чёрная юбка" and result["colour"] == "black"
    unsure = zero_shot.suggest(FakeClip([skirt]).vector, garments, colours)
    assert unsure["colour"] is None and unsure["name"] == "Юбка"
    # Category is decided by the summed share of its garments, then the best garment inside it.
    jeans, trousers = 3, 2
    trousers_cat = zero_shot.suggest(FakeClip([jeans, trousers, 20]).vector, garments, colours)
    assert trousers_cat["category"] == "Брюки" and trousers_cat["category_confidence"] > .99


def test_suggest_endpoint(tmp_path):
    with TestClient(create_app(tmp_path, tmp_path / "missing")) as client:
        service = client.app.state.search
        service.model_dir = tmp_path / "no-model"
        assert client.post("/api/suggest", files={"image": ("x.png", png(), "image/png")}).status_code == 503
        service.model_dir = tmp_path
        (tmp_path / "model.safetensors").touch()
        service.encoder = FakeClip([0, 20 + 10])  # dress, green
        response = client.post("/api/suggest", files={"image": ("x.png", png(), "image/png")})
        assert response.status_code == 200, response.text
        assert response.json()["name"] == "Зелёное платье" and response.json()["category"] == "Платья"
        assert client.post("/api/suggest", files={"image": ("x.jpg", b"nope", "image/jpeg")}).status_code == 422


@pytest.mark.parametrize("use_short_path", [True, False])
def test_translator_tokenizer_loads_from_cyrillic_folder(tmp_path, use_short_path):
    """sentencepiece cannot open non-ASCII paths on Windows; both workarounds must load the tokenizer."""
    import shutil
    from ml.translation import TRANSLATOR_DIR, load_tokenizer
    if not (TRANSLATOR_DIR / "source.spm").exists():
        pytest.skip("Translator not downloaded")
    folder = tmp_path / "папка переводчика"
    folder.mkdir()
    for name in ("source.spm", "target.spm", "vocab.json", "tokenizer_config.json"):
        shutil.copy(TRANSLATOR_DIR / name, folder / name)
    tokenizer = load_tokenizer(folder, use_short_path=use_short_path)
    assert tokenizer("красное платье")["input_ids"][-1] == tokenizer.eos_token_id


def test_feature_cache_persists_catalogue_only(tmp_path):
    from ml.feature_cache import FeatureCache
    path = tmp_path / "features.npz"
    cache = FeatureCache(path, stamp="v1")
    cache.put("clip", "demo", 7, np.ones(4, np.float32))
    cache.put("colour", "demo", 7, [.1, .2, .3, .4])
    cache.put("clip", "wardrobe", "abc", np.zeros(4, np.float32))
    cache.save()
    again = FeatureCache(path, stamp="v1")
    np.testing.assert_array_equal(again.get("clip", "demo", 7), np.ones(4))
    assert again.get("colour", "demo", 7).dtype == np.float64  # colour scores keep full precision
    assert again.get("clip", "wardrobe", "abc") is None  # personal photos are not written to disk
    assert FeatureCache(path, stamp="v2").get("clip", "demo", 7) is None  # other model or colour code
    path.write_bytes(b"broken")
    assert FeatureCache(path, stamp="v1").get("clip", "demo", 7) is None


def test_search_encodes_each_photo_once(tmp_path):
    calls = []

    class Counting(ColorHistogramEncoder):
        def images(self, images):
            calls.append(len(images))
            return super().images(images)

    with TestClient(create_app(tmp_path, tmp_path / "missing")) as client:
        service = client.app.state.search
        service.model_dir = tmp_path
        (tmp_path / "model.safetensors").touch()
        service.encoder = Counting()
        def add(colour):
            client.post("/api/wardrobe", data={"name": colour, "category": "Верх"},
                        files={"image": ("x.png", png(colour), "image/png")})
        photo = {"image": ("q.png", png(), "image/png")}
        add("red"); add("blue")
        assert client.post("/api/search", data={"source": "wardrobe"}, files=photo).status_code == 200
        assert calls == [2, 1]  # two wardrobe photos, then the query
        add("white")
        client.post("/api/search", data={"source": "wardrobe"}, files=photo)
        assert calls == [2, 1, 1, 1]  # only the new photo is encoded
