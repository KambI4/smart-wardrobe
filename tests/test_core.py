from io import BytesIO
import sqlite3
import numpy as np
import pytest
import torch
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import create_app
from backend.config import ROOT
from backend.dataset import FashionDataset
from ml.metrics import recall_at_k, identity_retrieval
from ml.training import ProjectionAdapters, ProjectionTrainer
from scripts.audit_data import product_id, split_for, UnionFind
from ml.search import SearchService, ModelUnavailable


def png():
    stream = BytesIO()
    Image.new("RGB", (12, 16), "green").save(stream, "PNG")
    return stream.getvalue()


def test_wardrobe_persistence_and_invalid_inputs(tmp_path):
    with TestClient(create_app(tmp_path, tmp_path / "missing")) as client:
        assert client.get("/api/data").status_code == 503
        assert client.get("/api/data/0/image").status_code == 404
        assert client.post("/api/search", data={"source":"demo","text":" "}).status_code == 422
        assert client.post("/api/search", data={"source":"wrong","text":"dress"}).status_code == 422
        assert client.post("/api/wardrobe", data={"name":"Bad","category":"Top"}, files={"image":("file.jpg",b"not an image","image/jpeg")}).status_code == 422
        assert client.post("/api/wardrobe", data={"name":" ","category":"Top"}, files={"image":("file.png",png(),"image/png")}).status_code == 422
        assert client.post("/api/wardrobe", data={"name":"Large","category":"Top"}, files={"image":("file.jpg",b"a"*(10*1024*1024+1),"image/jpeg")}).status_code == 413
        response = client.post("/api/wardrobe", data={"name":"Платье","category":"Платья"}, files={"image":("../../escape.png",png(),"image/png")})
        assert response.status_code == 201, response.text
        item = response.json()
        assert '/' not in item['id']
        assert client.get(item['image_url']).headers['content-type'] == 'image/jpeg'
        assert client.patch(f"/api/wardrobe/{item['id']}", json={"name":"Новое","category":"Другое"}).status_code == 200
    with TestClient(create_app(tmp_path, tmp_path / "missing")) as client:
        assert client.get('/api/wardrobe').json()['items'][0]['name'] == 'Новое'
        assert client.delete(f"/api/wardrobe/{item['id']}").status_code == 204
        assert client.get(item['image_url']).status_code == 404
        assert not list((tmp_path/'photos').iterdir())


def test_recall_is_fraction_not_hit_rate():
    assert recall_at_k([[1,2,3],[7,8]], [{1,4},{7}], 2) == .75
    with pytest.raises(ValueError): recall_at_k([[1]], [set()])
    with pytest.raises(ValueError): recall_at_k([[1,1]], [{1}], 2)
    metrics = identity_retrieval(np.array([[1.,0],[1.,0],[0,1.],[0,1.]]), ['a','a','b','b'], [10,11,20,21])
    assert metrics['recall_at_5'] == 1
    assert metrics['queries'] == metrics['gallery'] == 2


def test_checkpoint_and_training(tmp_path):
    torch.manual_seed(42)
    model = ProjectionAdapters(4)
    trainer = ProjectionTrainer(model)
    image = torch.randn(8,4); text = torch.randn(8,4); labels = torch.arange(8)
    before = model.image.weight.detach().clone()
    assert np.isfinite(trainer.step(image,text,labels))
    assert not torch.equal(before, model.image.weight)
    trainer.save(tmp_path/'adapter.pt', {'seed':42})
    restored, metadata = ProjectionTrainer.load(tmp_path/'adapter.pt')
    torch.testing.assert_close(model.images(image), restored.images(image))
    assert metadata['seed'] == 42


def test_product_and_union_split():
    assert product_id('56037632_10') == '56037632'
    assert product_id('malformed') is None
    union = UnionFind(); union.union('a','b'); union.union('c','b')
    assert split_for(union.find('a')) == split_for(union.find('c'))


def test_similar_card_excluded_before_limit(tmp_path):
    from ml.encoders import ColorHistogramEncoder
    with TestClient(create_app(tmp_path, tmp_path / "missing")) as client:
        service = client.app.state.search
        service.model_dir = tmp_path
        (tmp_path / "model.safetensors").touch()
        service.encoder = ColorHistogramEncoder()
        def add(name):
            return client.post("/api/wardrobe", data={"name": name, "category": "Top"},
                               files={"image": ("test.png", png(), "image/png")}).json()["id"]
        first = add("A")
        path = f"/api/similar/wardrobe/{first}?source=wardrobe&limit=1"
        assert client.get(path).json()["items"] == []
        second = add("B")
        response = client.get(path).json()
        assert response["catalog_size"] == 1
        assert [item["id"] for item in response["items"]] == [second]
        assert client.get("/api/similar/wardrobe/unknown?source=wardrobe").status_code == 404


def test_missing_model_is_explicit(tmp_path):
    service = SearchService(tmp_path/'missing-model', None, None, tmp_path/'catalog.json')
    assert not service.status()['available']
    with pytest.raises(ModelUnavailable, match='CLIP'):
        service.search('demo', 'dress', None, 5)


def test_real_manifest_no_leakage():
    manifest = ROOT/'data/derived/manifest.sqlite3'
    if not manifest.exists(): pytest.skip('Run data audit first')
    with sqlite3.connect(manifest) as db:
        for field in ('product_id','image_hash','component'):
            count = db.execute(f"SELECT COUNT(*) FROM (SELECT {field} FROM records WHERE split!='excluded' GROUP BY {field} HAVING COUNT(DISTINCT split)>1)").fetchone()[0]
            assert count == 0, field
        assert db.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 201624


def test_real_dataset_bounded_page():
    data = FashionDataset(ROOT/'data/fashion200k')
    if not data.total: pytest.skip('Local data absent')
    page = data.page(99,3)
    assert len(page['items']) == 3 and page['items'][0]['id'] == 99
    assert data.thumbnail(0).startswith(b'\xff\xd8')
