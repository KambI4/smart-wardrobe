import json


def comparison_example(directory, dataset, case):
    def read(filename):
        return json.loads((directory / filename).read_text(encoding="utf-8"))

    example = read("paired-review.json")["examples"][case]
    query, target = example["query"], example["target"]
    models = []
    for method in ("CLIP", "CLIP-adapted"):
        rows = read(f"test-{method}-rankings.json")
        record = next(row for row in rows if row["query"] == query)
        if record["relevant"] != [target]:
            raise ValueError("Unexpected target in saved ranking")
        ranking = record["ranked"]
        models.append({
            "method": method,
            "rank": ranking.index(target) + 1,
            "gallery_size": len(ranking),
            "items": [dataset.metadata(i) for i in ranking[:5]],
        })
    return {"query": dataset.metadata(query), "target": dataset.metadata(target), "models": models}
