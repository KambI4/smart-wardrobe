"""Stream all Parquet rows; retain metadata and hashes, never the full image corpus."""
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw
import pyarrow.parquet as pq

from backend.config import DATASET, ROOT


def product_id(value):
    match = re.fullmatch(r"(\d+)_(\d+)", value or "")
    return match.group(1) if match else None


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        node = value
        while self.parent[node] != node:
            node = self.parent[node]
        while value != node:
            nxt = self.parent[value]
            self.parent[value] = node
            value = nxt
        return node

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def split_for(key, seed=42):
    value = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 2**32
    return "train" if value < .7 else "val" if value < .85 else "test"


def main():
    out = ROOT / "data/derived"
    out.mkdir(parents=True, exist_ok=True)
    reports = ROOT / "experiments/data-audit"
    reports.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(out / "manifest.sqlite3")
    db.execute("DROP TABLE IF EXISTS records")
    db.execute("""CREATE TABLE records (id INTEGER PRIMARY KEY, shard TEXT, local_row INTEGER,
      item_id TEXT, product_id TEXT, category1 TEXT, category2 TEXT, category3 TEXT, text TEXT,
      image_hash TEXT, width INTEGER, height INTEGER, format TEXT, exclusion TEXT,
      component TEXT, split TEXT)""")
    counts, nulls, formats = Counter(), Counter(), Counter()
    hashes = {}
    union = UnionFind()
    samples, sample_rows = [], []
    invalid, duplicates = [], Counter()
    index = 0
    for path in sorted(DATASET.glob("*.parquet")):
        file = pq.ParquetFile(path)
        local_row = 0
        for batch in file.iter_batches(batch_size=64):
            pending = []
            for row in batch.to_pylist():
                item = row.get("item_ID")
                product = product_id(item)
                group = product or f"invalid:{index}"
                union.find(group)
                category = ' '.join((row.get("category3") or "").lower().split())
                caption = ' '.join((row.get("text") or "").lower().split())
                raw = (row.get("image") or {}).get("bytes")
                digest = hashlib.sha256(raw).hexdigest() if raw else ""
                reasons = []
                for field in ("category1", "category2", "category3", "text", "item_ID"):
                    if not row.get(field):
                        nulls[field] += 1
                if not product:
                    reasons.append("unrecognized_item_ID")
                if not category:
                    reasons.append("missing_category3")
                width = height = 0
                fmt = ""
                try:
                    with Image.open(BytesIO(raw or b"")) as image:
                        width, height, fmt = image.width, image.height, image.format
                        image.verify()
                    formats[fmt] += 1
                except (OSError, ValueError):
                    reasons.append("invalid_image")
                if digest:
                    if digest in hashes:
                        duplicates["image_bytes"] += 1
                        union.union(group, hashes[digest])
                        reasons.append("duplicate_image_bytes")
                    else:
                        hashes[digest] = group
                # Product identity and exact image duplicates define leakage groups.
                # Generic captions such as "dress" are not product identifiers.
                if reasons:
                    invalid.append({"id": index, "item_ID": item, "reason": ";".join(reasons)})
                if local_row in (0, 1, 50) and width:
                    with Image.open(BytesIO(raw)) as image:
                        image = image.convert("RGB")
                        image.thumbnail((210, 240))
                        tile = Image.new("RGB", (250, 315), "#f8f7f4")
                        tile.paste(image, ((250-image.width)//2, 5))
                        draw = ImageDraw.Draw(tile)
                        draw.text((10, 250), f"row {index} | {item}", fill="#333333")
                        words = (row.get("category3") or "").split()
                        lines, line = [], ""
                        for word in words:
                            if len(line + word) > 34:
                                lines.append(line); line = ""
                            line += word + " "
                        lines.append(line)
                        draw.multiline_text((10, 269), '\n'.join(lines[:3]), fill="#555555")
                        samples.append(tile)
                        sample_rows.append({"id": index, **{k: row.get(k) for k in ("item_ID", "category1", "category2", "category3", "text")}})
                counts[row.get("category1")] += 1
                pending.append((index, path.name, local_row, item, product, row.get("category1"),
                    row.get("category2"), row.get("category3"), row.get("text"), digest,
                    width, height, fmt, ";".join(reasons), "", ""))
                local_row += 1
                index += 1
            db.executemany("INSERT INTO records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", pending)
        db.commit()
        print(f"Scanned {path.name}: {local_row} rows; total {index}", flush=True)
    split_counts, components = Counter(), Counter()
    updates = []
    for row_id, product, excluded in db.execute("SELECT id,product_id,exclusion FROM records"):
        component = union.find(product or f"invalid:{row_id}")
        split = "excluded" if excluded else split_for(component)
        updates.append((component, split, row_id))
        split_counts[split] += 1
        components[component] += 1
    db.executemany("UPDATE records SET component=?,split=? WHERE id=?", updates)
    db.execute("CREATE INDEX IF NOT EXISTS record_split ON records(split,category1)")
    db.commit()
    with (out / "split.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "item_ID", "product_id", "image_sha256", "component", "split", "exclusion"])
        writer.writerows(db.execute("SELECT id,item_id,product_id,image_hash,component,split,exclusion FROM records"))
    # Evenly distributed categories; max 48 valid train rows per category for a small live catalog.
    demo = []
    for category in sorted(counts):
        demo.extend(r[0] for r in db.execute("SELECT MIN(id) FROM records WHERE split='train' AND category1=? GROUP BY product_id ORDER BY MIN(id) LIMIT 48", (category,)))
    (out / "demo-catalog.json").write_text(json.dumps({"ids": sorted(demo), "source": "train", "per_category_max": 48}, indent=2), encoding="utf-8")
    report = {"rows": index, "files": len(list(DATASET.glob('*.parquet'))), "categories": dict(counts),
              "missing_metadata": dict(nulls), "formats": dict(formats), "duplicates": dict(duplicates),
              "duplicate_item_ids": db.execute("SELECT COUNT(*) FROM (SELECT item_id FROM records GROUP BY item_id HAVING COUNT(*)>1)").fetchone()[0],
              "unique_products": db.execute("SELECT COUNT(DISTINCT product_id) FROM records").fetchone()[0],
              "split_counts": dict(split_counts), "components": len(components),
              "largest_component_rows": max(components.values(), default=0),
              "image_validation": "Pillow header and verify for every row; full decode for 27 review samples only",
              "hash_scope": "SHA256 of encoded bytes, not perceptual deduplication",
              "demo_size": len(demo), "excluded_rows": len(invalid), "seed": 42}
    (reports / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports / "samples.json").write_text(json.dumps(sample_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (reports / "exclusions.json").write_text(json.dumps(invalid, ensure_ascii=False, indent=2), encoding="utf-8")
    for start in range(0, len(samples), 9):
        sheet = Image.new("RGB", (750, 945), "white")
        for i, tile in enumerate(samples[start:start+9]):
            sheet.paste(tile, ((i%3)*250, (i//3)*315))
        sheet.save(reports / f"samples-{start//9+1}.jpg", quality=90)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
