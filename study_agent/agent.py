import os
import sys

from langchain.agents import create_agent
from langchain.agents.middleware import (HumanInTheLoopMiddleware, ModelCallLimitMiddleware,
                                         ModelFallbackMiddleware, ToolCallLimitMiddleware,
                                         ToolErrorMiddleware)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

from . import config

SIDE_EFFECT_TOOLS = ("update_weakness_tracker", "save_study_plan")


async def mcp_tools() -> list:
    client = MultiServerMCPClient({"study-tracker": {
        "transport": "stdio",
        "command": sys.executable,
        "args": ["-m", "study_agent.mcp_server"],
        "cwd": str(config.ROOT),
        "env": dict(os.environ),
    }})
    tools = await client.get_tools()
    for t in tools:
        t.handle_tool_error = True
    return tools


def on_tool_error(error: Exception, request) -> str:
    return (f"Tool {request.tool_call['name']} failed: {type(error).__name__}: {error}. "
            "Fix the input or tell the student.")


def make_agent(llm, tools, lectures: list[str] | None = None, fallbacks: list | None = None):
    fallbacks = config.get_fallbacks() if fallbacks is None else fallbacks
    return create_agent(
        llm,
        tools,
        system_prompt=config.prompt("system") + (
            "\nAvailable lecture files (plan and quiz only on what these cover):\n"
            + "\n".join(lectures) if lectures else ""),
        checkpointer=InMemorySaver(),  # short-term conversation memory
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={
                name: {"allowed_decisions": ["approve", "reject"]} for name in SIDE_EFFECT_TOOLS}),
            ModelCallLimitMiddleware(run_limit=config.MAX_MODEL_CALLS, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=config.MAX_TOOL_CALLS, exit_behavior="continue"),
            *([ModelFallbackMiddleware(*fallbacks)] if fallbacks else []),
            ToolErrorMiddleware(on_error=on_tool_error),
        ],
    )
