import sqlite3
from pathlib import Path
from uuid import uuid4


class WardrobeStore:
    def __init__(self, directory: Path):
        self.directory = directory
        self.photos = directory / "photos"
        self.photos.mkdir(parents=True, exist_ok=True)
        self.database = directory / "wardrobe.sqlite3"
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS items (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def connect(self):
        db = sqlite3.connect(self.database)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def serialize(row):
        return {**dict(row), "image_url": f"/api/wardrobe/{row['id']}/image"}

    def list(self):
        with self.connect() as db:
            return [self.serialize(r) for r in db.execute("SELECT * FROM items ORDER BY created_at DESC, id")]

    def get(self, item_id: str):
        with self.connect() as db:
            row = db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        if row is None:
            raise KeyError(item_id)
        return self.serialize(row)

    def path(self, item_id: str):
        # Only an identifier present in SQLite may be used as a photo filename.
        self.get(item_id)
        return self.photos / f"{item_id}.jpg"

    def add(self, name: str, category: str, image):
        item_id = uuid4().hex
        path = self.photos / f"{item_id}.jpg"
        image.thumbnail((1600, 1600))
        image.save(path, "JPEG", quality=92)
        try:
            with self.connect() as db:
                db.execute("INSERT INTO items (id,name,category) VALUES (?,?,?)", (item_id, name, category))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return self.get(item_id)

    def update(self, item_id: str, name: str, category: str):
        self.get(item_id)
        with self.connect() as db:
            db.execute("UPDATE items SET name=?,category=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                       (name, category, item_id))
        return self.get(item_id)

    def delete(self, item_id: str):
        path = self.path(item_id)
        with self.connect() as db:
            db.execute("DELETE FROM items WHERE id=?", (item_id,))
        path.unlink(missing_ok=True)
