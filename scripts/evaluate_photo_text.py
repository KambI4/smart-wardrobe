"""Compare top-five photo searches before and after a refinement on 20 reference items."""
import json
from PIL import Image, ImageDraw
from backend.config import DATASET, MODEL_DIR, ROOT
from backend.dataset import FashionDataset
from ml.search import SearchService


def main():
    out = ROOT / "experiments/photo-text-001"
    out.mkdir(exist_ok=True)
    catalog = ROOT / "data/derived/demo-catalog.json"
    ds = FashionDataset(DATASET)
    service = SearchService(MODEL_DIR, ds, None, catalog)
    ids = json.loads(catalog.read_text())["ids"]
    tasks = {"dresses": ["бордовое", "без рукавов", "красное", "с длинным рукавом"],
             "skirts": ["синяя", "чёрная", "красная", "белая"],
             "jackets": ["серая", "коричневая", "синяя", "чёрная"],
             "tops": ["без рукавов", "с коротким рукавом", "зелёное", "розовое"],
             "pants": ["белые", "чёрные", "серые", "синие"]}
    runs = []
    for category, changes in tasks.items():
        refs = [i for i in ids if ds.row(i)["category1"] == category]
        for ref, change in zip(refs[::12], changes):
            photo = ds.image(ref)
            def retrieve(text):
                response = service.search("demo", text, photo, 5, exclude_id=ref, reference_category=category)
                return [r["id"] for r in response["items"]]
            before, after = retrieve(None), retrieve(change)
            pool = sorted(set(before + after))
            n = len(runs)
            if n % 4 == 0:
                sheet = Image.new("RGB", (1320, 640), "white")
            for col, i in enumerate([ref, *pool]):
                im = ds.image(i)
                im.thumbnail((118, 140))
                x,y = 120*col, 160*(n%4)
                sheet.paste(im,(x,y))
                ImageDraw.Draw(sheet).text((x,y+140),f"{n+1}.{col}",fill="black")
            if n%4 == 3:
                sheet.save(out / f"review-{n//4+1}.png")
            runs.append(dict(reference=ref, change=change, before=before, after=after, review=pool))
    (out / "rankings.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
