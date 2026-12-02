"""Train projections by epoch, select on validation, then evaluate a sealed test gallery."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from backend.config import DATASET, MODEL_DIR, ROOT
from backend.dataset import FashionDataset
from ml.encoders import ClipEncoder, MODEL_ID, REVISION
from ml.metrics import identity_retrieval
from ml.training import ProjectionAdapters, ProjectionTrainer
from scripts.experiment import prepare_features


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def projected(model, features):
    with torch.inference_mode():
        return model.images(torch.from_numpy(features["images"])).numpy()


def evaluate(features, vectors, detailed=False):
    return identity_retrieval(vectors, features["products"], features["ids"], include_rankings=detailed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "configs/comparison.json").read_text())
    write(out / "config.json", config)
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(config["seed"])
    dataset = FashionDataset(DATASET)
    encoder = ClipEncoder(MODEL_DIR)

    def features(split):
        size = config["products_per_category"][split]
        batch = prepare_features(split, size, encoder, dataset, out, config["seed"])
        assert len(set(batch["products"])) == 5 * size
        return batch

    train = features("train")
    val = features("val")
    images = torch.from_numpy(train["images"])
    texts = torch.from_numpy(train["texts"])
    labels = torch.from_numpy(np.unique(train["labels"], return_inverse=True)[1])
    model = ProjectionAdapters()
    trainer = ProjectionTrainer(model, config["learning_rate"], config["weight_decay"], config["temperature"])
    log = []
    best = -1.
    for epoch in range(1, config["epochs"] + 1):
        loss_sum = 0.
        for indices in torch.randperm(len(images), generator=generator).split(config["batch_size"]):
            loss_sum += len(indices) * trainer.step(images[indices], texts[indices], labels[indices])
        vectors = projected(model, val)
        score = evaluate(val, vectors)["recall_at_5"]
        log.append({"epoch": epoch, "mean_loss": loss_sum / len(images), "validation_recall5": score})
        write(out / "training.json", log)
        print(log[-1], flush=True)
        if score > best:
            best = score
            trainer.save(out / "adapter.pt", {"epoch": epoch, "model_id": MODEL_ID, "revision": REVISION})
            best_vectors = vectors.copy()
    selected, metadata = trainer.load(out / "adapter.pt")
    np.testing.assert_allclose(best_vectors, projected(selected, val), atol=1e-7)
    digest = hashlib.sha256((out / "adapter.pt").read_bytes()).hexdigest()
    write(out / "selection.json", {**metadata, "sha256": digest, "validation_recall5": best})
    test = features("test")
    groups = [set(part["products"]) for part in (train, val, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    results = {}
    for split, part in [("val", val), ("test", test)]:
        results[split] = {}
        for name, vectors in [("HSV", part["histograms"]), ("CLIP", part["images"]),
                              ("CLIP-adapted", projected(selected, part))]:
            result = evaluate(part, vectors, detailed=True)
            write(out / f"{split}-{name}-rankings.json", result.pop("rankings"))
            results[split][name] = result
    write(out / "results.json", results)


if __name__ == "__main__":
    main()
