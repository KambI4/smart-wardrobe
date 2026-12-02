"""Bounded row-group reads; no full image table is held in memory."""
from bisect import bisect_right
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageOps

FIELDS = ["category1", "category2", "category3", "text", "item_ID"]


class FashionDataset:
    def __init__(self, directory: Path):
        self.directory = directory
        self.groups = []
        self.starts = []
        self.total = 0
        self.files = sorted(directory.glob("*.parquet"))
        for path in self.files:
            file = pq.ParquetFile(path)
            for group in range(file.num_row_groups):
                self.starts.append(self.total)
                self.groups.append((path, group))
                self.total += file.metadata.row_group(group).num_rows

    @lru_cache(maxsize=4)
    def _group(self, number: int):
        path, group = self.groups[number]
        return pq.ParquetFile(path).read_row_group(group).to_pylist()

    def row(self, index: int):
        if not 0 <= index < self.total:
            raise IndexError("Запись не найдена")
        group = bisect_right(self.starts, index) - 1
        return self._group(group)[index - self.starts[group]]

    def metadata(self, index: int):
        row = self.row(index)
        return {"id": index, **{k: row.get(k) for k in FIELDS},
                "image_url": f"/api/data/{index}/image"}

    def page(self, offset: int, limit: int):
        return {"items": [self.metadata(i) for i in range(offset, min(offset + limit, self.total))],
                "total": self.total, "offset": offset, "limit": limit, "files": len(self.files)}

    def image(self, index: int) -> Image.Image:
        value = self.row(index).get("image") or {}
        raw = value.get("bytes")
        if not raw:
            # Embedded paths are dataset metadata, never arbitrary local file paths.
            raise ValueError("В записи отсутствуют байты изображения")
        with Image.open(BytesIO(raw)) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    @lru_cache(maxsize=128)
    def thumbnail(self, index: int) -> bytes:
        image = self.image(index)
        image.thumbnail((640, 800))
        result = BytesIO()
        image.save(result, "JPEG", quality=88)
        return result.getvalue()
