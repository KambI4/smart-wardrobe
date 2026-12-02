"""One-time public weights download into the project. No paid API or dataset downloads."""
import os
from backend.config import MODEL_DIR, ROOT
os.environ.setdefault("HF_HOME", str(ROOT / "runtime/huggingface"))
from huggingface_hub import snapshot_download
from ml.encoders import MODEL_ID, REVISION

if __name__ == "__main__":
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=str(MODEL_DIR),
                      allow_patterns=["config.json", "pytorch_model.bin", "preprocessor_config.json",
                                      "tokenizer*", "special_tokens_map.json", "vocab.json", "merges.txt", "README.md"])
    print(f"Model ready: {MODEL_DIR}")
