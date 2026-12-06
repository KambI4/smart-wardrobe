"""Re-evaluate confidence groups on frozen top-five results and photo labels."""
import csv
import json
from backend.config import ROOT, MODEL_DIR, DATASET
from backend.dataset import FashionDataset
from ml.attributes import attributes, catalogue_english
from ml.encoders import ClipEncoder
from ml.translation import LocalTranslator
from ml.visual_checks import VisualChecks


def main():
    source = ROOT / "experiments/groups-001"
    rows = json.loads((source / "rankings.json").read_text(encoding="utf8"))
    with (source / "review.csv").open(encoding="utf-8-sig") as stream:
        labels = list(csv.DictReader(stream))
    encoder = ClipEncoder(MODEL_DIR)
    checks = VisualChecks(encoder)
    dataset = FashionDataset(DATASET)
    translator = LocalTranslator()
    for n, row in enumerate(rows):
        english = catalogue_english(row["query"]) or translator.english(row["query"])
        category, features = attributes(english)
        images = [dataset.image(item["id"]) for item in row["items"]]
        margins = checks.margins(encoder.images(images), category, features, english)
        for j, item in enumerate(row["items"]):
            label = labels[n*5+j]
            assert int(label["id"]) == item["id"]
            label["margin"] = min(float(v[j]) for v in margins.values())

    def stats(split, threshold):
        subset = [x for x in labels if x["split"] == split]
        kept = [x for x in subset if x["group"] == "strong" and x["margin"] >= threshold]
        hits = sum(int(x["all_visible"]) for x in kept)
        positive = sum(int(x["all_visible"]) for x in subset)
        return hits, len(kept), positive, 1.25*hits/(len(kept)+.25*positive)

    threshold = max([-.04, -.025, -.015, -.01, -.005, 0, .005, .01], key=lambda t: stats("dev", t)[3])
    print(threshold, stats("dev", threshold), stats("test", threshold))
    for label in labels:
        label["new_group"] = "strong" if label["group"] == "strong" and label["margin"] >= threshold else "similar"
    with (ROOT / "experiments/groups-002/review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=labels[0])
        writer.writeheader()
        writer.writerows(labels)


if __name__ == "__main__":
    main()
