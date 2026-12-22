"""Read text inside images (scanned pages, screenshots in slides). Runs locally."""
import hashlib
import io
import json
import logging

from . import config

CACHE_FILE = config.STORAGE_DIR / "ocr_cache.json"  # fixed at import, shared with evaluate.py
_engine = None
_cache = None


def image_text(image_bytes: bytes) -> str:
    """OCR one image; results are cached so re-indexing is fast."""
    global _engine, _cache
    if _cache is None:
        _cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    key = hashlib.sha1(image_bytes).hexdigest()
    if key not in _cache:
        from PIL import Image
        from rapidocr import RapidOCR

        if _engine is None:
            _engine = RapidOCR()
            logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        with Image.open(io.BytesIO(image_bytes)) as image:
            if min(image.size) < 60:  # icons and bullets
                _cache[key] = ""
                return ""
            result = _engine(image.convert("RGB"))
        lines = zip(result.txts or (), result.scores or ())
        _cache[key] = "\n".join(text for text, score in lines if score >= 0.7)
    return _cache[key]


def save_cache() -> None:
    if _cache is not None:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")


def merge(text: str, extra: str) -> str:
    """Add OCR lines that the text layer does not already contain."""
    def key(value):
        return "".join(c for c in value.lower() if c.isalnum())

    known = key(text)
    new = [line for line in extra.splitlines() if key(line) and key(line) not in known]
    return "\n".join([text, *new]).strip()
