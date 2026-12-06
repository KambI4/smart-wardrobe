import logging
import os
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

TRANSLATOR_ID = "Helsinki-NLP/opus-mt-ru-en"
TRANSLATOR_REVISION = "fbd6dc73284f95536648512cc21d57f19191961a"
TRANSLATOR_DIR = Path(__file__).resolve().parents[1] / "models/opus-mt-ru-en"
REQUIRED_FILES = ("config.json", "pytorch_model.bin", "source.spm", "target.spm", "vocab.json")


def short_path(directory):
    """ASCII 8.3 spelling of a Windows path, or None if the volume has no short names."""
    if os.name != "nt":
        return None
    import ctypes
    buffer = ctypes.create_unicode_buffer(32768)
    if ctypes.windll.kernel32.GetShortPathNameW(str(directory), buffer, len(buffer)) and buffer.value.isascii():
        return buffer.value
    return None


@contextmanager
def spm_from_bytes():
    """sentencepiece opens files through a narrow-character path and fails on Cyrillic folders
    on Windows; read the model into memory instead so the path never reaches it."""
    import sentencepiece
    from transformers.models.marian import tokenization_marian as marian
    original = getattr(marian, "load_spm", None)

    def load(path, sp_model_kwargs):
        processor = sentencepiece.SentencePieceProcessor(**sp_model_kwargs)
        processor.LoadFromSerializedProto(Path(path).read_bytes())
        return processor

    marian.load_spm = load
    try:
        yield
    finally:
        marian.load_spm = original


def load_tokenizer(directory, use_short_path=True):
    from transformers import MarianTokenizer
    text = str(directory)
    if not text.isascii() and use_short_path:
        text = short_path(directory) or text
    if text.isascii():
        return MarianTokenizer.from_pretrained(text, local_files_only=True)
    with spm_from_bytes():
        return MarianTokenizer.from_pretrained(text, local_files_only=True)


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
            if not all((Path(self.directory) / name).is_file() for name in REQUIRED_FILES):
                raise TranslationUnavailable("Переводчик не найден. Запустите START.cmd или выполните python -m scripts.download_translator")
            try:
                from transformers import MarianMTModel
                self.tokenizer = load_tokenizer(self.directory)
                self.model = MarianMTModel.from_pretrained(self.directory, local_files_only=True).eval()
            except (ImportError, OSError, ValueError, RuntimeError) as error:
                logging.exception("Translator failed to load from %s", self.directory)
                raise TranslationUnavailable("Не удалось загрузить локальный переводчик. Подробности в журнале сервера.") from error
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, num_beams=4, max_new_tokens=160)
        translated = self.tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
        if not translated:
            raise TranslationUnavailable("Перевод не получен. Попробуйте переформулировать описание.")
        return translated
