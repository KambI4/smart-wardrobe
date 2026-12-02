"""Compare paired top-five decisions and export representative test photos."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from backend.config import DATASET
from backend.dataset import FashionDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory

    def rankings(method):
        path = directory / f"test-{method}-rankings.json"
        return {r["query"]: r for r in json.loads(path.read_text())}

    original = rankings("CLIP")
    adapted = rankings("CLIP-adapted")
    groups = {"gained": [], "lost": [], "both_hit": [], "both_missed": []}
    for q, record in original.items():
        target, = record["relevant"]
        before = target in record["ranked"][:5]
        after = target in adapted[q]["ranked"][:5]
        case = {(False, True): "gained", (True, False): "lost",
                (True, True): "both_hit", (False, False): "both_missed"}[before, after]
        groups[case].append(q)
    data = FashionDataset(DATASET)
    examples = {}
    for case, queries in groups.items():
        if not queries:
            continue
        query = min(queries)
        target, = original[query]["relevant"]
        ids = [query, target, original[query]["ranked"][0], adapted[query]["ranked"][0]]
        sheet = Image.new("RGB", (800, 260), "white")
        draw = ImageDraw.Draw(sheet)
        for col, (role, index) in enumerate(zip(("Query", "Same item", "CLIP top 1", "Adapted top 1"), ids)):
            photo = data.image(index)
            photo.thumbnail((190, 210))
            x = col * 200
            sheet.paste(photo, (x + (200 - photo.width)//2, 4))
            draw.text((x+6, 220), f"{role} | row {index}", fill="black")
            draw.text((x+6, 237), data.row(index)["item_ID"], fill="black")
        sheet.save(directory / f"example-{case}.jpg", quality=90)
        examples[case] = {"query": query, "target": target,
                          "original_rank": original[query]["ranked"].index(target)+1,
                          "adapted_rank": adapted[query]["ranked"].index(target)+1}
    review = {"counts": {k: len(v) for k, v in groups.items()}, "examples": examples}
    (directory / "paired-review.json").write_text(json.dumps(review, indent=2))
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
