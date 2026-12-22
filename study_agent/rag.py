"""Load -> clean -> chunk -> embed -> store -> retrieve."""
import io
import re
import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config, ocr


class LocalEmbeddings(Embeddings):
    """Multilingual (Arabic + English) embeddings that run on the laptop."""

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(config.EMBEDDING_MODEL)

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def _needs_ocr(page, text: str) -> bool:
    """Scanned or picture-heavy PDF page."""
    if len(text.strip()) < 200:
        return True
    import pypdfium2.raw as pdfium_c

    width, height = page.get_size()
    area = 0.0
    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
        left, bottom, right, top = obj.get_bounds()
        area += max(0, right - left) * max(0, top - bottom)
    return area > 0.15 * width * height


def read_pdf(path: Path) -> list[tuple[str, str]]:
    import pypdfium2 as pdfium
    from pypdf import PdfReader

    texts = [p.extract_text() or "" for p in PdfReader(path).pages]
    document = pdfium.PdfDocument(path)
    parts = []
    for i, text in enumerate(texts):
        page = document[i]
        if _needs_ocr(page, text):
            buffer = io.BytesIO()
            page.render(scale=2).to_pil().save(buffer, format="PNG")
            text = ocr.merge(text, ocr.image_text(buffer.getvalue()))
        parts.append((f"page {i + 1}", text))
    document.close()
    return parts


def _shape_text(shapes) -> list[str]:
    """Text of slide shapes, including tables, groups and pictures."""
    found = []
    for shape in shapes:
        if shape.shape_type == 6:  # group
            found += _shape_text(shape.shapes)
            continue
        if shape.has_text_frame:
            found.append(shape.text_frame.text)
        elif getattr(shape, "has_table", False) and shape.has_table:
            found += [" | ".join(c.text for c in row.cells) for row in shape.table.rows]
        try:
            blob = shape.image.blob
        except (AttributeError, ValueError, KeyError):
            continue
        try:
            found.append(ocr.image_text(blob))
        except OSError:  # vector formats such as WMF/EMF cannot be opened
            pass
    return found


def read_file(path: Path) -> list[tuple[str, str]]:
    """Return (location, text) pairs for one lecture file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".pptx":
        from pptx import Presentation

        return [(f"slide {i}", "\n".join(_shape_text(slide.shapes)))
                for i, slide in enumerate(Presentation(path).slides, 1)]
    if suffix == ".docx":
        from docx import Document as Docx

        return [("document", "\n".join(p.text for p in Docx(path).paragraphs))]
    if suffix in (".txt", ".md"):
        return [("document", path.read_text(encoding="utf-8", errors="replace"))]
    return []


def clean(text: str) -> str:
    text = text.replace("\x00", "").replace("\x0b", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_chunks(folder: Path) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        try:
            print(f"Reading {path.name}", flush=True)
            parts = read_file(path)
            ocr.save_cache()
        except Exception as error:  # one broken file must not stop ingestion
            print(f"Skipped {path.name}: {error}", file=sys.stderr)
            continue
        name = path.relative_to(folder).as_posix()
        number = 0
        for location, text in parts:
            for piece in splitter.split_text(clean(text)):
                number += 1
                chunks.append(Document(
                    page_content=piece,
                    metadata={"source": f"{name}, {location}, chunk {number}"}))
    return chunks


def open_store(embeddings: Embeddings | None = None) -> Chroma:
    return Chroma(
        collection_name="lectures",
        embedding_function=embeddings or LocalEmbeddings(),
        persist_directory=str(config.STORAGE_DIR / "chroma"))


def ingest(folder: Path = config.LECTURES_DIR, embeddings: Embeddings | None = None) -> int:
    chunks = load_chunks(folder)
    if not chunks:
        raise SystemExit(f"No readable lectures in {folder}")
    store = open_store(embeddings)
    store.reset_collection()
    for start in range(0, len(chunks), 500):
        store.add_documents(chunks[start:start + 500])
    return len(chunks)


if __name__ == "__main__":
    print(f"Indexed {ingest()} chunks.")
