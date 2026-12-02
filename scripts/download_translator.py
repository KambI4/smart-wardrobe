from huggingface_hub import snapshot_download
from ml.translation import TRANSLATOR_DIR, TRANSLATOR_ID, TRANSLATOR_REVISION

if __name__ == "__main__":
    snapshot_download(TRANSLATOR_ID, revision=TRANSLATOR_REVISION, local_dir=TRANSLATOR_DIR,
                      allow_patterns=["*.json", "*.spm", "pytorch_model.bin", "README.md"])
