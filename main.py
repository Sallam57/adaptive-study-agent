"""Command-line chat that shows each lifecycle step: python main.py"""
import asyncio

from langgraph.types import Command

from study_agent import config
from study_agent.agent import make_agent, mcp_tools
from study_agent.rag import open_store
from study_agent.tools import build_tools


async def run_turn(agent, payload, settings):
    """Stream one turn; return the pending confirmation request, if any."""
    async for update in agent.astream(payload, settings, stream_mode="updates"):
        if "__interrupt__" in update:
            return update["__interrupt__"][0].value
        for node, data in update.items():
            for message in (data or {}).get("messages", []):
                if getattr(message, "tool_calls", None):
                    for call in message.tool_calls:
                        print(f"  [action] {call['name']} {call['args']}")
                elif message.type == "tool":
                    print(f"  [observation] {str(message.content)[:200]}")
                elif message.type == "ai" and message.text:
                    print(f"\nAgent: {message.text}\n")
    return None


async def main():
    llm = config.get_llm()
    store = open_store()
    if not store.get(limit=1)["ids"]:
        raise SystemExit("Index is empty. Run: python -m study_agent.rag")
    lectures = sorted({m["source"].split(", ")[0] for m in store.get(include=["metadatas"])["metadatas"]})
    agent = make_agent(llm, build_tools(llm, store) + await mcp_tools(), lectures)
    settings = {"configurable": {"thread_id": "cli"}}
    print("Study agent. Type 'exit' to quit.")
    while True:
        text = input("You: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue
        payload = {"messages": [{"role": "user", "content": text}]}
        try:
            while request := await run_turn(agent, payload, settings):
                decisions = []
                for action in request["action_requests"]:
                    answer = input(f"Allow {action['name']} {action['args']}? [y/N] ")
                    decisions.append(
                        {"type": "approve"} if answer.strip().lower() == "y"
                        else {"type": "reject", "message": "The student declined."})
                payload = Command(resume={"decisions": decisions})
        except Exception as error:
            print(f"Model or connection error: {error}")


if __name__ == "__main__":
    asyncio.run(main())
