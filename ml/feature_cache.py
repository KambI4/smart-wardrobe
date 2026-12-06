"""Per-photo features for search. Fashion200K rows are immutable, so their features are kept on disk."""
import hashlib
import logging
from pathlib import Path

import numpy as np

from ml.encoders import MODEL_ID, REVISION

FIELDS = ("clip", "colour", "shape")


def default_stamp():
    # Colour evidence is computed by ml/shades.py: any change there invalidates the stored file.
    shades = (Path(__file__).with_name("shades.py")).read_bytes()
    return f"{MODEL_ID}@{REVISION}/shades-{hashlib.sha256(shades).hexdigest()[:16]}/v1"


class FeatureCache:
    def __init__(self, path: Path | None = None, stamp: str | None = None, capacity: int = 60000):
        self.path, self.capacity = path, capacity
        self.stamp = stamp or default_stamp()
        self.tables = {field: {} for field in FIELDS}
        self.dirty = False
        self._load()

    def get(self, field, source, item_id):
        return self.tables[field].get((source, item_id))

    def put(self, field, source, item_id, vector):
        table = self.tables[field]
        table[(source, item_id)] = np.asarray(vector)
        self.dirty = self.dirty or source == "demo"
        while len(table) > self.capacity:
            table.pop(next(iter(table)))  # oldest first

    def _load(self):
        if not (self.path and self.path.exists()):
            return
        try:
            with np.load(self.path, allow_pickle=False) as data:
                if str(data["stamp"]) != self.stamp:
                    logging.info("Feature cache %s is outdated and will be rebuilt", self.path)
                    return
                for field in FIELDS:
                    for item_id, vector in zip(data[f"{field}_ids"].tolist(), data[f"{field}_vectors"]):
                        self.tables[field][("demo", item_id)] = vector
        except (OSError, ValueError, KeyError):
            logging.warning("Feature cache %s is unreadable and will be rebuilt", self.path, exc_info=True)
            self.tables = {field: {} for field in FIELDS}

    def save(self):
        """Write catalogue features atomically; wardrobe features stay in memory."""
        if not (self.dirty and self.path):
            return
        arrays = {"stamp": np.array(self.stamp)}
        for field, table in self.tables.items():
            ids = [key[1] for key in table if key[0] == "demo"]
            arrays[f"{field}_ids"] = np.array(ids, dtype=np.int64)
            arrays[f"{field}_vectors"] = np.stack([table[("demo", i)] for i in ids]) if ids else np.zeros((0, 1))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(self.path)
        self.dirty = False
