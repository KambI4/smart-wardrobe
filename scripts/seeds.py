"""Repeat the comparison-001 projection training with other training seeds on its saved features.

Protocol: experiments/seeds-001/protocol.md. Only the mini-batch order changes between seeds.
The test split is evaluated once per seed, after the epoch has been chosen on validation.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from backend.config import ROOT
from ml.metrics import identity_retrieval
from ml.training import ProjectionAdapters, ProjectionTrainer


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load(base, split):
    with np.load(base / f"{split}-features.npz") as data:
        return {key: data[key] for key in ("images", "texts", "ids", "products", "labels")}


def projected(model, features):
    with torch.inference_mode():
        return model.images(torch.from_numpy(features["images"])).numpy()


def hits(features, vectors):
    """Per-query 0/1 hit in the top 5, ordered by query row id, plus Recall@5."""
    result = identity_retrieval(vectors, features["products"], features["ids"], include_rankings=True)
    per_query = {r["query"]: int(bool(set(r["ranked"][:5]) & set(r["relevant"]))) for r in result["rankings"]}
    return result["recall_at_5"], np.array([per_query[q] for q in sorted(per_query)])


def train(config, train_part, val, seed):
    """Same loop as scripts/compare.py; returns the validation-selected model and the epoch log."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    images = torch.from_numpy(train_part["images"])
    texts = torch.from_numpy(train_part["texts"])
    labels = torch.from_numpy(np.unique(train_part["labels"], return_inverse=True)[1])
    model = ProjectionAdapters()
    trainer = ProjectionTrainer(model, config["learning_rate"], config["weight_decay"], config["temperature"])
    log, best, best_state, best_epoch = [], -1., None, None
    for epoch in range(1, config["epochs"] + 1):
        loss_sum = 0.
        for indices in torch.randperm(len(images), generator=generator).split(config["batch_size"]):
            loss_sum += len(indices) * trainer.step(images[indices], texts[indices], labels[indices])
        score = identity_retrieval(projected(model, val), val["products"], val["ids"])["recall_at_5"]
        log.append({"epoch": epoch, "mean_loss": loss_sum / len(images), "validation_recall5": score})
        if score > best:  # strict: the earliest epoch wins ties
            best, best_epoch = score, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval(), log, best_epoch, best


def mcnemar_exact(b, c):
    """Two-sided exact McNemar test on discordant pairs (binomial, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1., 2 * tail)


def bootstrap_difference(adapted, original, resamples, seed, interval):
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(adapted), size=(resamples, len(adapted)))
    differences = adapted[samples].mean(axis=1) - original[samples].mean(axis=1)
    alpha = (1 - interval) / 2
    low, high = np.quantile(differences, [alpha, 1 - alpha])
    return float(low), float(high)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/seeds.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="*", help="Subset of the configured seeds (for checks)")
    args = parser.parse_args()
    plan = json.loads(args.config.read_text(encoding="utf-8"))
    base = ROOT / plan["base_run"]
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    seeds = args.seeds or plan["training_seeds"]
    if not set(seeds) <= set(plan["training_seeds"]):
        raise SystemExit("Only seeds fixed in the protocol may be run")
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "config.json", {"plan": plan, "training": config, "seeds_run": seeds})

    torch.set_num_threads(plan["torch_threads"])
    torch.use_deterministic_algorithms(True)
    train_part, val, test = (load(base, split) for split in ("train", "val", "test"))
    original_recall, original_hits = hits(test, test["images"])
    boot = plan["bootstrap"]

    runs = []
    for seed in seeds:
        model, log, epoch, val_recall = train(config, train_part, val, seed)
        test_recall, adapted_hits = hits(test, projected(model, test))  # test read once, after selection
        b = int(((adapted_hits == 1) & (original_hits == 0)).sum())
        c = int(((adapted_hits == 0) & (original_hits == 1)).sum())
        low, high = bootstrap_difference(adapted_hits, original_hits, boot["resamples"], boot["seed"], boot["interval"])
        run = {"seed": seed, "selected_epoch": epoch, "validation_recall5": val_recall,
               "test_recall5": test_recall, "difference": test_recall - original_recall,
               "only_adapted": b, "only_original": c, "mcnemar_p": mcnemar_exact(b, c),
               "bootstrap_difference_95": [low, high], "training": log}
        runs.append(run)
        torch.save(model.state_dict(), args.out / f"adapter-seed{seed}.pt")
        print(f"seed {seed}: epoch {epoch}, val {val_recall:.4f}, test {test_recall:.4f}, "
              f"b={b} c={c} p={run['mcnemar_p']:.4f} CI=[{low:+.4f}, {high:+.4f}]", flush=True)

    scores = np.array([r["test_recall5"] for r in runs])
    summary = {
        "original_test_recall5": original_recall,
        "seeds": len(runs),
        "test_recall5_mean": float(scores.mean()),
        "test_recall5_std": float(scores.std(ddof=1)) if len(runs) > 1 else None,
        "test_recall5_min": float(scores.min()), "test_recall5_max": float(scores.max()),
        "difference_mean": float(scores.mean() - original_recall),
        "seeds_above_original": int((scores > original_recall).sum()),
        "seeds_ci_excludes_zero": int(sum(r["bootstrap_difference_95"][0] > 0 for r in runs)),
        "stable_by_protocol": bool((scores > original_recall).all()),
    }
    write(args.out / "runs.json", runs)
    write(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
