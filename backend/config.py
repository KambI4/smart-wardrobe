import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "fashion200k"
RUNTIME = Path(os.environ.get("WARDROBE_RUNTIME", str(ROOT / "runtime")))
MODEL_DIR = ROOT / "models" / "clip-vit-base-patch32"
MAX_UPLOAD = 10 * 1024 * 1024
