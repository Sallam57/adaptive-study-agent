import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

LECTURES_DIR = ROOT / "data" / "lectures"
STORAGE_DIR = Path(os.getenv("STUDY_STORAGE", ROOT / "storage"))
PROMPTS_DIR = ROOT / "prompts"

# RAG parameters (justify in the report; compare alternatives with evaluate.py)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_K = 4
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Stop conditions
MAX_MODEL_CALLS = 12
MAX_TOOL_CALLS = 15


def prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8")


def get_llm(model: str | None = None):
    from langchain_openai import ChatOpenAI

    missing = [v for v in ("LLM_API_KEY", "LLM_MODEL") if not os.getenv(v)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in .env (see .env.example).")
    return ChatOpenAI(
        model=model or os.environ["LLM_MODEL"],
        api_key=os.environ["LLM_API_KEY"],
        base_url=os.getenv("LLM_BASE_URL"),
        temperature=0.2,
        timeout=90,
        max_retries=1,  # fail fast so a fallback model can take over
    )


def get_fallbacks() -> list:
    """Backup models, tried in order when the main one fails."""
    names = os.getenv("LLM_FALLBACK_MODELS", "").split(",")
    return [get_llm(name.strip()) for name in names if name.strip()]
