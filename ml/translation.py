import re
from functools import lru_cache
from pathlib import Path

TRANSLATOR_ID = "Helsinki-NLP/opus-mt-ru-en"
TRANSLATOR_REVISION = "fbd6dc73284f95536648512cc21d57f19191961a"
TRANSLATOR_DIR = Path(__file__).resolve().parents[1] / "models/opus-mt-ru-en"


class TranslationUnavailable(Exception):
    pass


class LocalTranslator:
    def __init__(self, directory=TRANSLATOR_DIR):
        self.directory = directory
        self.model = None

    @lru_cache(maxsize=128)
    def english(self, query):
        if not re.search("[А-Яа-яЁё]", query):
            return query
        import torch
        if self.model is None:
            try:
                from transformers import MarianMTModel, MarianTokenizer
                self.tokenizer = MarianTokenizer.from_pretrained(self.directory, local_files_only=True)
                self.model = MarianMTModel.from_pretrained(self.directory, local_files_only=True).eval()
            except (ImportError, OSError, ValueError) as error:
                raise TranslationUnavailable("Для русского поиска установите зависимости и выполните python -m scripts.download_translator") from error
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, num_beams=4, max_new_tokens=160)
        translated = self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
        if not translated:
            raise TranslationUnavailable("Перевод не получен. Попробуйте переформулировать описание.")
        return translated
