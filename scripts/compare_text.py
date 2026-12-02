"""Evaluate frozen English text retrieval on manually labelled and catalogue queries."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from backend.config import MODEL_DIR, ROOT
from ml.encoders import ClipEncoder, MODEL_ID, REVISION
from ml.metrics import recall_at_k
from ml.training import ProjectionTrainer


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate(texts, images, ids, relevance):
    ranked = ids[np.argsort(-(texts @ images.T), axis=1, kind="stable")].tolist()
    expected = list(relevance.values())
    if any(not relevant or not set(relevant).issubset(ids) for relevant in expected):
        raise ValueError("Relevant item outside gallery")
    return {"recall5": recall_at_k(ranked, expected), "queries": len(expected), "gallery": len(ids),
            "rankings": [{"query": q, "relevant": relevance[q], "ranked": row}
                         for q, row in zip(relevance, ranked)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = ROOT / "experiments/comparison-001"
    protocol = ROOT / "experiments/text-001"
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = source / "adapter.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == json.loads((source / "selection.json").read_text())["sha256"]
    torch.set_num_threads(4)
    adapter, metadata = ProjectionTrainer.load(checkpoint)
    assert (metadata["model_id"], metadata["revision"]) == (MODEL_ID, REVISION)
    clip = ClipEncoder(MODEL_DIR)
    manual = json.loads((protocol / "queries.json").read_text(encoding="utf-8"))
    summary = {}
    with closing(sqlite3.connect(ROOT / "data/derived/manifest.sqlite3")) as db:
        for split in ("val", "test"):
            part = np.load(source / f"{split}-features.npz")
            _, first = np.unique(part["products"], return_index=True)
            first = sorted(first, key=lambda i: int(part["ids"][i]))
            by_category = {}
            for i in first:
                category, = db.execute("SELECT category1 FROM records WHERE id=?", (int(part["ids"][i]),)).fetchone()
                by_category.setdefault(category, []).append(i)
            subset = sorted(i for category in by_category.values() for i in category[:6])
            assert len(subset) == 30 and len(first) == 150
            catalogue = {}
            for i in first:
                catalogue.setdefault(str(part["labels"][i]), []).append(int(part["ids"][i]))
            summary[split] = {}
            for task, indices, labels in (("natural", subset, manual[split]), ("catalogue", first, catalogue)):
                queries = list(labels)
                text = np.concatenate([clip.texts(queries[i:i+8]) for i in range(0, len(queries), 8)])
                images = part["images"][indices]
                ids = part["ids"][indices]
                with torch.inference_mode():
                    trained_text = adapter.texts(torch.from_numpy(text)).numpy()
                    trained_images = adapter.images(torch.from_numpy(images)).numpy()
                summary[split][task] = {}
                for name, query, gallery in [("original", text, images), ("adapted", trained_text, trained_images)]:
                    scores = evaluate(query, gallery, ids, labels)
                    save(out / f"{split}-{task}-{name}.json", scores.pop("rankings"))
                    summary[split][task][name] = scores
            if split == "val":
                val = summary["val"]["natural"]
                chosen = "adapted" if val["adapted"]["recall5"] > val["original"]["recall5"] else "original"
                save(out / "selection.json", {"chosen": chosen, "validation": val, "adapter_sha256": digest,
                     "queries_sha256": hashlib.sha256((protocol / "queries.json").read_bytes()).hexdigest()})
    save(out / "results.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
