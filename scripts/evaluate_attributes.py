"""Compare production retrieval with a fixed visual attribute reranker."""
import argparse
import json
from pathlib import Path


import numpy as np
from PIL import Image, ImageDraw

from backend.config import DATASET, MODEL_DIR, ROOT
from backend.dataset import FashionDataset
from ml.attributes import attributes
from ml.search import SearchService

OUT = ROOT / "experiments/attributes-001"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    dataset = FashionDataset(DATASET)
    service = SearchService(MODEL_DIR, dataset, None, ROOT / "data/derived/demo-catalog.json")
    queries = (OUT / "queries.txt").read_text(encoding="utf-8-sig").splitlines()
    results = []
    for n, query in enumerate(queries):
        response = service.search("demo", query, None, dataset.total)
        items = response["items"]
        english = response["translation"] or query
        category, terms = attributes(english)
        reranked = items
        if category and terms:
            noun = {"dresses":"dress", "skirts":"skirt", "tops":"top", "jackets":"jacket", "pants":"pants"}[category]
            prompts = [f"a photo of a {noun} with {term}" for term in terms]
            vectors = service.encoder.texts(prompts)
            ids = {item["id"] for item in items}
            key = next(k for k in service.cache if set(k[1]) == ids)
            embeddings = dict(zip(key[1], service.cache[key][0]))
            def score(item):
                similarities = vectors @ embeddings[item["id"]]
                return item["score"] + float(np.min(similarities)) * 0.7
            reranked = sorted(items, key=lambda item: (-score(item), str(item["id"])))
        baseline = [item["id"] for item in items[:5]]
        variant = [item["id"] for item in reranked[:5]]
        review = sorted(set(baseline + variant))
        results.append(dict(query=query, split="development" if n < 10 else "test",
                            english=english, terms=terms, baseline=baseline, variant=variant, review=review))
        if n % 5 == 0:
            sheet = Image.new("RGB", (1200, 850), "white")
        for j, index in enumerate(review):
            photo = dataset.image(index)
            photo.thumbnail((116, 148))
            x, y = 120*j, 170*(n%5)
            sheet.paste(photo, (x+(120-photo.width)//2, y))
            ImageDraw.Draw(sheet).text((x+3, y+149), f"{n+1}.{j+1}", fill="black")
        if n % 5 == 4:
            sheet.save(out / f"review-{n//5+1}.jpg", quality=92)
        print(n+1, flush=True)
    (out / "rankings.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
