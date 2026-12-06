import argparse
import csv
import json
from PIL import Image, ImageDraw
from backend.config import ROOT, DATASET, MODEL_DIR
from backend.dataset import FashionDataset
from ml.search import SearchService

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=False)
    dataset = FashionDataset(DATASET)
    search = SearchService(MODEL_DIR, dataset, None, ROOT / "data/derived/demo-catalog.json")
    old = json.loads((ROOT / "experiments/photo-text-002/rankings.json").read_text(encoding="utf8"))
    known = set()
    for run in ("photo-text-001", "photo-text-002"):
        with (ROOT / "experiments" / run / "visual-review.csv").open(encoding="utf-8-sig") as stream:
            known.update((int(x["reference"]), int(x["item"])) for x in csv.DictReader(stream))
    rows = []
    for n, row in enumerate(old):
        ref = row["reference"]
        print(n + 1, flush=True)
        response = search.search("demo", row["change"], dataset.image(ref), 5, ref, dataset.row(ref)["category1"])
        ids = [item["id"] for item in response["items"]]
        pool = sorted(k for k in ids if (ref,k) not in known)
        if n%4 == 0:
            sheet = Image.new("RGB",(960,760),"white")
        for j, index in enumerate([ref,*pool]):
            im = dataset.image(index)
            im.thumbnail((155,165))
            x,y = j*160,n%4*190
            sheet.paste(im,(x,y))
            ImageDraw.Draw(sheet).text((x,y+165), f"{n+1}.{j}", fill="black")
        if n%4 == 3:
            sheet.save(out/f"new-{n//4+1}.png")
        rows.append(dict(reference=ref,change=row["change"],before=row["after"],after=ids,new=pool))
    (out/"rankings.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf8")


if __name__ == "__main__":
    main()
