"""Web interface for the agent: python -m study_agent.gui  (local only)."""
import asyncio
import json
import threading
import uuid
import webbrowser

import uvicorn
from langgraph.types import Command
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from . import config, db
from .agent import make_agent, mcp_tools
from .rag import open_store
from .tools import build_tools

PORT = 8765
PAGE = config.ROOT / "web" / "index.html"


def as_text(content) -> str:
    """Tool results are strings, or lists of text blocks for MCP tools."""
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def create_app(agent, sources: list[str]) -> Starlette:
    lock = asyncio.Lock()
    pending: dict[str, int] = {}  # thread -> number of actions waiting for the student

    async def events(thread: str, payload):
        settings = {"configurable": {"thread_id": thread}}

        def line(kind, **data):
            return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"

        async with lock:
            try:
                async for update in agent.astream(payload, settings, stream_mode="updates"):
                    if "__interrupt__" in update:
                        actions = update["__interrupt__"][0].value["action_requests"]
                        pending[thread] = len(actions)
                        yield line("confirm", actions=[
                            {"name": a["name"], "args": a["args"]} for a in actions])
                        continue
                    for data in update.values():
                        for message in (data or {}).get("messages", []):
                            if getattr(message, "tool_calls", None):
                                for call in message.tool_calls:
                                    yield line("action", name=call["name"], args=call["args"])
                            elif message.type == "tool":
                                yield line("observation", name=message.name,
                                           content=as_text(message.content))
                            elif message.type == "ai" and message.text:
                                yield line("reply", content=str(message.text))
            except Exception as error:
                yield line("error", content=f"{type(error).__name__}: {error}")
            yield line("weakness", topics=db.weakness_report())

    def stream(thread, payload):
        return StreamingResponse(events(thread, payload), media_type="application/x-ndjson")

    async def body(request) -> dict | None:
        # Requiring JSON stops other websites from posting to this local server.
        if not request.headers.get("content-type", "").startswith("application/json"):
            return None
        return await request.json()

    async def index(_):
        return FileResponse(PAGE)

    async def state(_):
        return JSONResponse({"sources": sources, "weakness": db.weakness_report(),
                             "thread": uuid.uuid4().hex})

    async def chat(request):
        data = await body(request)
        if not data or not str(data.get("message", "")).strip():
            return JSONResponse({"error": "empty message"}, status_code=400)
        thread = str(data["thread"])
        if thread in pending:
            return JSONResponse({"error": "answer the confirmation first"}, status_code=409)
        return stream(thread, {"messages": [{"role": "user", "content": data["message"]}]})

    async def confirm(request):
        data = await body(request)
        thread = str((data or {}).get("thread"))
        answers = (data or {}).get("approve", [])
        if pending.get(thread) != len(answers):
            return JSONResponse({"error": "nothing to confirm"}, status_code=409)
        del pending[thread]
        decisions = [{"type": "approve"} if ok is True else
                     {"type": "reject", "message": "The student declined."} for ok in answers]
        return stream(thread, Command(resume={"decisions": decisions}))

    return Starlette(
        routes=[Route("/", index), Route("/api/state", state),
                Route("/api/chat", chat, methods=["POST"]),
                Route("/api/confirm", confirm, methods=["POST"])],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])])


async def main():
    llm = config.get_llm()
    store = open_store()
    metadatas = store.get(include=["metadatas"])["metadatas"]
    if not metadatas:
        raise SystemExit("Index is empty. Run setup.bat first.")
    sources = sorted(m["source"] for m in metadatas)
    lectures = sorted({s.split(", ")[0] for s in sources})
    agent = make_agent(llm, build_tools(llm, store) + await mcp_tools(), lectures)
    url = f"http://127.0.0.1:{PORT}"
    print(f"Study agent interface: {url}  (close this window to stop)")
    threading.Timer(1.5, webbrowser.open, [url]).start()
    await uvicorn.Server(uvicorn.Config(
        create_app(agent, sources), host="127.0.0.1", port=PORT, log_level="warning")).serve()


if __name__ == "__main__":
    asyncio.run(main())
