"""Paired language check using the frozen English test gallery and relevance labels."""
import argparse
import json
import numpy as np
import torch
from pathlib import Path
from backend.config import ROOT, MODEL_DIR
from ml.encoders import ClipEncoder
from ml.translation import LocalTranslator, TRANSLATOR_REVISION
from scripts.compare_text import evaluate, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    torch.set_num_threads(4)
    pairs = json.loads((ROOT/"experiments/russian-001/queries.json").read_text(encoding="utf-8"))
    records = json.loads((ROOT/"experiments/text-001/run/test-natural-original.json").read_text())
    ids = np.array(sorted(records[0]["ranked"]))
    expected = {row["query"]: row["relevant"] for row in records}
    assert set(pairs) == set(expected) and all(sorted(row["ranked"]) == ids.tolist() for row in records)
    with np.load(ROOT/"experiments/comparison-001/test-features.npz") as features:
        by_id = {int(row): i for i, row in enumerate(features["ids"])}
        images = features["images"][[by_id[i] for i in ids]]
    clip = ClipEncoder(MODEL_DIR)
    translator = LocalTranslator()
    english = list(expected)
    russian = [pairs[key] for key in english]
    translated = [translator.english(query) for query in russian]
    result = {"translator_revision": TRANSLATOR_REVISION, "translations": dict(zip(russian, translated))}
    for language, queries, labels in [("en", english, expected),
                                      ("ru", translated, {pairs[k]: v for k,v in expected.items()})]:
        vectors = np.concatenate([clip.texts(queries[i:i+8]) for i in range(0,len(queries),8)])
        result[language] = evaluate(vectors, images, ids, labels)
        print(language, result[language]["recall5"], flush=True)
    save(out, result)


if __name__ == "__main__":
    main()
