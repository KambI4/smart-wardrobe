"""Reproducible bounded pilot. Test is never read by the smoke command."""
import argparse
import hashlib
import importlib.metadata
import json
import random
import sqlite3
import time
from pathlib import Path
import numpy as np
import torch

from backend.config import DATASET, MODEL_DIR, ROOT
from backend.dataset import FashionDataset
from ml.encoders import ClipEncoder, ColorHistogramEncoder, MODEL_ID, REVISION
from ml.metrics import identity_retrieval
from ml.training import ProjectionAdapters, ProjectionTrainer


def prepare_features(split, per_category, encoder, dataset, directory, seed=42):
    manifest = ROOT / "data/derived/manifest.sqlite3"
    db = sqlite3.connect(manifest)
    pairs = {}
    for row_id, product, category, caption in db.execute(
        "SELECT id,product_id,category1,category3 FROM records WHERE split=? ORDER BY id", (split,)
    ):
        pair = pairs.setdefault(product, [])
        if len(pair) < 2:
            pair.append((row_id, product, category, caption))
    db.close()
    rows = []
    for category in sorted({pair[0][2] for pair in pairs.values()}):
        products = [p for p, pair in pairs.items() if len(pair) == 2 and all(r[2] == category for r in pair)]
        products.sort(key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())
        for product in products[:per_category]:
            rows.extend((i, p, caption) for i, p, _, caption in pairs[product])
    rows.sort(key=lambda r: r[0])
    ids = [r[0] for r in rows]
    products = [r[1] for r in rows]
    labels = [' '.join(r[2].lower().split()) for r in rows]
    image_parts, text_parts, hist_parts = [], [], []
    histogram = ColorHistogramEncoder()
    for start in range(0, len(rows), 8):
        images = [dataset.image(i) for i in ids[start:start+8]]
        image_parts.append(encoder.images(images))
        text_parts.append(encoder.texts(labels[start:start+8]))
        hist_parts.append(histogram.images(images))
    result = {"images": np.concatenate(image_parts), "texts": np.concatenate(text_parts),
              "histograms": np.concatenate(hist_parts), "ids": np.array(ids),
              "products": np.array(products), "labels": np.array(labels)}
    np.savez_compressed(directory / f"{split}-features.npz", **result)
    print(f"Prepared {split}: {len(ids)} images, {len(set(products))} products", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    directory = ROOT / "experiments" / config["run_name"]
    if (directory / "config.json").exists():
        raise SystemExit("Run already exists. Choose a new run_name; previous evidence is preserved.")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    seed = config["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    dataset = FashionDataset(DATASET)
    encoder = ClipEncoder(MODEL_DIR)
    train = prepare_features("train", config["train_products_per_category"], encoder, dataset, directory)
    val = prepare_features("val", config["val_products_per_category"], encoder, dataset, directory)
    # Backbone stays frozen. The trainable part runs on CPU cached 512-dimensional features.
    adapters = ProjectionAdapters()
    trainer = ProjectionTrainer(adapters, config["learning_rate"])
    vocab = {label: i for i, label in enumerate(sorted(set(train["labels"])))}
    image_x, text_x = torch.from_numpy(train["images"]), torch.from_numpy(train["texts"])
    labels = torch.tensor([vocab[label] for label in train["labels"]])
    generator = torch.Generator().manual_seed(seed)
    before = adapters.image.weight.detach().clone()
    logs, best_score, best_step = [], -1., 0
    original = identity_retrieval(val["images"], val["products"], val["ids"])
    baseline = identity_retrieval(val["histograms"], val["products"], val["ids"])
    for step in range(config["steps"]):
        indices = torch.randperm(len(image_x), generator=generator)[:config["batch_size"]]
        loss = trainer.step(image_x[indices], text_x[indices], labels[indices])
        with torch.inference_mode():
            adapted = adapters.images(torch.from_numpy(val["images"])).numpy()
        metrics = identity_retrieval(adapted, val["products"], val["ids"])
        logs.append({"step": step+1, "loss": loss, "val_recall_at_5": metrics["recall_at_5"]})
        # First step wins ties; test never participates in selection.
        if metrics["recall_at_5"] > best_score:
            best_score, best_step = metrics["recall_at_5"], step+1
            trainer.save(directory / "adapter.pt", {"model_id": MODEL_ID, "revision": REVISION,
                         "seed": seed, "step": best_step, "smoke_only": config["smoke_only"]})
    restored, metadata = ProjectionTrainer.load(directory / "adapter.pt")
    with torch.inference_mode():
        selected = restored.images(torch.from_numpy(val["images"])).numpy()
    roundtrip = ProjectionTrainer.load(directory / "adapter.pt")[0]
    with torch.inference_mode():
        np.testing.assert_allclose(selected, roundtrip.images(torch.from_numpy(val["images"])).numpy(), atol=1e-7)
    report = {"stage": "smoke" if config["smoke_only"] else "validation", "split": "val",
              "test_evaluated": False, "original_clip": original, "color_histogram": baseline,
              "trained_projection": identity_retrieval(selected, val["products"], val["ids"]),
              "best_step": best_step, "trainable_parameters": sum(p.numel() for p in adapters.parameters()),
              "weights_changed": not torch.equal(before, adapters.image.weight),
              "checkpoint_roundtrip": True, "backbone_device": encoder.device,
              "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else 0,
              "seconds": time.perf_counter()-began, "initial_weights": {"id":MODEL_ID,"revision":REVISION},
              "versions": {name:importlib.metadata.version(name) for name in ("torch","transformers","numpy","Pillow","pyarrow")},
              "note": "Small validation pilot; not a final quality estimate or evidence of visual similarity between different products."}
    (directory / "training.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")
    (directory / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
