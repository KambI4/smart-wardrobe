"""Colour check of demo-catalogue search (experiments/colour-001/protocol.md).

Step 1 (default): run the fixed queries, save rankings and blind review sheets (photos without titles).
Step 2 (--summarise): read the visual labels in labels.csv and write summary.json.
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from backend.config import DATASET, MODEL_DIR, ROOT
from backend.dataset import FashionDataset
from ml.search import SearchService

OUT = ROOT / "experiments/colour-001"
CELL_W, CELL_H, LABEL_W = 128, 186, 150


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def queries():
    plan = json.loads((OUT / "queries.json").read_text(encoding="utf-8"))
    result = []
    for split in ("development", "holdout"):
        result += [{"split": split, "kind": "text", "text": text} for text in plan["text"][split]]
        result += [{"split": split, "kind": "photo", "reference": ref, "text": colour}
                   for ref, colour in plan["photo_refinement"][split]]
    for number, query in enumerate(result, 1):
        query["number"] = number
    return result, plan["limit"]


def run():
    dataset = FashionDataset(DATASET)
    service = SearchService(MODEL_DIR, dataset, None, ROOT / "data/derived/demo-catalog.json",
                            features_path=ROOT / "runtime/clip-features.npz")
    plan, limit = queries()
    rows = []
    for query in plan:
        if query["kind"] == "text":
            response = service.search("demo", query["text"], None, limit)
        else:
            ref = query["reference"]
            response = service.search("demo", query["text"], dataset.image(ref), limit, exclude_id=ref,
                                      reference_category=dataset.row(ref)["category1"])
        rows.append({**query, "translation": response.get("translation"), "note": response.get("search_note"),
                     "catalog_size": response["catalog_size"],
                     "results": [{"id": i["id"], "title": i.get("category3"), "group": i.get("match_group")}
                                 for i in response["items"]]})
        print(query["number"], query["text"], len(response["items"]), flush=True)
    (OUT / "rankings.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    big, small = font(15), font(12)
    for page in range(0, len(rows), 4):
        sheet = Image.new("RGB", (LABEL_W + CELL_W * (limit + 1), CELL_H * 4), "white")
        draw = ImageDraw.Draw(sheet)
        for line, row in enumerate(rows[page:page + 4]):
            y = line * CELL_H
            draw.text((6, y + 10), f"{row['number']}. {row['text']}", fill="black", font=big)
            draw.text((6, y + 32), "фото + цвет" if row["kind"] == "photo" else "текст", fill="gray", font=small)
            photos = ([("эталон", row["reference"])] if row["kind"] == "photo" else []) + \
                     [(f"{row['number']}.{k}", r["id"]) for k, r in enumerate(row["results"], 1)]
            for column, (label, item_id) in enumerate(photos):
                image = dataset.image(item_id)
                image.thumbnail((CELL_W - 6, CELL_H - 30))
                x = LABEL_W + column * CELL_W
                sheet.paste(image, (x + (CELL_W - image.width) // 2, y + 2))
                draw.text((x + 4, y + CELL_H - 24), f"{label}  {item_id}", fill="black", font=small)
            draw.line((0, y + CELL_H - 1, sheet.width, y + CELL_H - 1), fill="#cccccc")
        sheet.save(OUT / f"sheet-{page // 4 + 1}.jpg", quality=90)


def summarise():
    rows = json.loads((OUT / "rankings.json").read_text(encoding="utf-8"))
    with (OUT / "labels.csv").open(encoding="utf-8") as stream:
        labels = {(int(r["query"]), int(r["photo_id"])): r for r in csv.DictReader(stream)}
    summary = {"queries": [], "splits": {}}
    for row in rows:
        marks = [int(labels[(row["number"], r["id"])]["colour_ok"]) for r in row["results"]]
        summary["queries"].append({"number": row["number"], "split": row["split"], "kind": row["kind"],
                                   "text": row["text"], "top5": sum(marks[:5]), "top10": sum(marks[:10]),
                                   "results": len(marks)})
    for split in ("development", "holdout"):
        part = [q for q in summary["queries"] if q["split"] == split]
        top5 = sum(q["top5"] for q in part)
        n5 = sum(min(q["results"], 5) for q in part)
        summary["splits"][split] = {
            "top5_correct": top5, "top5_total": n5, "top5_share": top5 / n5,
            "top10_correct": sum(q["top10"] for q in part), "top10_total": sum(q["results"] for q in part),
            "queries_with_at_most_3_of_5": sum(q["top5"] <= 3 for q in part)}
    s = summary["splits"]
    summary["problem_confirmed"] = any(v["top5_share"] < .8 for v in s.values()) or \
        sum(v["queries_with_at_most_3_of_5"] for v in s.values()) >= 3
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["splits"], ensure_ascii=False, indent=2), "\nproblem_confirmed:", summary["problem_confirmed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarise", action="store_true")
    summarise() if parser.parse_args().summarise else run()
