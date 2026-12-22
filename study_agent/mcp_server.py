"""MCP server (stdio). Start alone with: python -m study_agent.mcp_server"""
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from . import db

server = FastMCP("study-tracker")


class Session(BaseModel):
    topic: str
    hours: float = Field(gt=0)


class Day(BaseModel):
    day: int = Field(ge=1)
    sessions: list[Session]


@server.tool()
def get_weakness_report() -> list[dict]:
    """Average quiz score per topic, weakest first. Empty if nothing is recorded yet."""
    return db.weakness_report()


@server.tool()
def list_quiz_history(limit: int = 20) -> list[dict]:
    """Most recent recorded quiz attempts."""
    return db.quiz_history(max(1, min(limit, 100)))


@server.tool()
def save_study_plan(course: str, plan: list[Day]) -> str:
    """Save a study plan. Writes data, so the client asks the student to confirm."""
    plan_id = db.save_plan(course, [day.model_dump() for day in plan])
    return f"Saved plan {plan_id} for {course}."


if __name__ == "__main__":
    server.run(transport="stdio")
