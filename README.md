# Adaptive Study Agent (AIM414)

An agent that plans revision, quizzes the student from their own lectures, tracks weak topics and rebuilds the plan.

## Setup (Python 3.11+)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```
Fill `.env` with a provider and a model that supports tool calling and structured output.

## Run
1. Put at least 10 lecture files (pdf, pptx, docx, md, txt) in `data/lectures/`.
2. `python -m study_agent.rag` builds the index (first run downloads the embedding model).
3. `python main.py` (terminal) or `python -m study_agent.gui` (web interface at http://127.0.0.1:8765; on Windows: run_gui.bat)
4. `python -m pytest` runs the offline tests.

## Architecture
```mermaid
flowchart LR
  S[Student] --> A[LangChain agent]
  A --> M[LLM]
  A --> T[Custom tools]
  A -- MCP over stdio --> P[study-tracker MCP server]
  T --> V[(Chroma: lecture chunks)]
  T --> D[(SQLite)]
  P --> D
```

## Agent lifecycle
Goal intake (chat), planning (system prompt and weakness report), tool selection and action (tool calls, printed as `[action]`), observation (`[observation]`), state update (conversation memory and SQLite), termination (final answer, or 12 model calls / 15 tool calls per turn).

## Tools
| Tool | Where | Side effect |
|---|---|---|
| search_lectures | local | no |
| generate_quiz | local | stores questions |
| grade_answer | local | stores the attempt, not yet counted |
| update_weakness_tracker | local | yes, asks for confirmation |
| build_study_plan | local | no |
| calculator | local | no |
| get_weakness_report | MCP | no |
| list_quiz_history | MCP | no |
| save_study_plan | MCP | yes, asks for confirmation |

`generate_quiz` and `grade_answer` save internal working data without confirmation; only confirmed results count.

## MCP server
Transport: stdio. The agent starts it automatically; alone: `python -m study_agent.mcp_server`.

## RAG choices (verify with `python evaluate.py`)
- Chunk size 800 characters, overlap 100, k = 4. Hit rate on 20 questions: 19/20 (k=2: 18/20, k=6: 20/20); chunk sizes 500, 800 and 1200 scored the same.
- Embeddings: paraphrase-multilingual-MiniLM-L12-v2, local, for Arabic and English.
- Scanned pages and pictures inside slides are read with local OCR (RapidOCR). Diagrams are not interpreted, only the text in them.

## AI assistance
An AI assistant (Claude) wrote the first version of the code, the interfaces and the report draft. The team then tested it and directed the changes that led to the final version; the assistant implemented them.

## Data
The lecture files belong to the course instructors and are not included. Put your own copies in `data/lectures/`, one folder per course. The report and slides are in `docs/`.
