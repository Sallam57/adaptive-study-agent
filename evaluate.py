"""Retrieval hit rate for several chunking settings.

Fill eval_questions.json with your own questions and the file that answers each one:
[{"question": "...", "file": "lecture3.pdf"}]
"""
import json

from study_agent import config, rag


def main():
    cases = json.loads((config.ROOT / "eval_questions.json").read_text(encoding="utf-8"))
    if not cases:
        raise SystemExit("Add questions to eval_questions.json first.")
    embeddings = rag.LocalEmbeddings()
    config.STORAGE_DIR = config.STORAGE_DIR / "eval"  # keep the real index untouched
    for size, overlap in ((500, 50), (800, 100), (1200, 150)):
        config.CHUNK_SIZE, config.CHUNK_OVERLAP = size, overlap
        rag.ingest(embeddings=embeddings)
        store = rag.open_store(embeddings)
        for k in (2, 4, 6):
            hits = sum(
                any(d.metadata["source"].startswith(c["file"])
                    for d in store.similarity_search(c["question"], k=k))
                for c in cases)
            print(f"chunk={size} overlap={overlap} k={k}: {hits}/{len(cases)}")


if __name__ == "__main__":
    main()
