"""Sanity check of the wardrobe auto-fill (ml/suggest.py) on the 30-photo text-001 test gallery.

The gallery is rebuilt with the rule of scripts/compare_text.py: the first photo of each test product,
ordered by id, six products per Fashion200K category. Output: experiments/suggest-001/results.json.
"""
import json
import sqlite3
from contextlib import closing

import numpy as np

from backend.config import DATASET, MODEL_DIR, ROOT
from backend.dataset import FashionDataset
from ml.search import SearchService

OUT = ROOT / "experiments/suggest-001"
EXPECTED = {"dresses": "Платья", "tops": "Верх", "pants": "Брюки", "skirts": "Юбки", "jackets": "Верхняя одежда"}


def gallery():
    part = np.load(ROOT / "experiments/comparison-001/test-features.npz")
    _, first = np.unique(part["products"], return_index=True)
    first = sorted(first, key=lambda i: int(part["ids"][i]))
    by_category = {}
    with closing(sqlite3.connect(ROOT / "data/derived/manifest.sqlite3")) as db:
        for i in first:
            category, = db.execute("SELECT category1 FROM records WHERE id=?", (int(part["ids"][i]),)).fetchone()
            by_category.setdefault(category, []).append(int(part["ids"][i]))
    ids = sorted(i for items in by_category.values() for i in items[:6])
    assert len(ids) == 30
    return ids


def main():
    dataset = FashionDataset(DATASET)
    service = SearchService(MODEL_DIR, dataset, None, ROOT / "data/derived/demo-catalog.json")
    rows = []
    for item_id in gallery():
        row = dataset.row(item_id)
        result = service.suggest(dataset.image(item_id))
        rows.append({"id": item_id, "category1": row["category1"], "title": row["category3"],
                     "expected": EXPECTED[row["category1"]], **result,
                     "category_ok": result["category"] == EXPECTED[row["category1"]]})
    correct = sum(r["category_ok"] for r in rows)
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"category_correct": correct, "photos": len(rows), "rows": rows},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"category correct: {correct}/{len(rows)}")
    for r in rows:
        if not r["category_ok"]:
            print(r["id"], r["title"], "->", r["category"], r["name"])


if __name__ == "__main__":
    main()
