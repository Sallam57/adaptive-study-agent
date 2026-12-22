"""Offline tests: no API key or model download needed."""
import asyncio

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.types import Command

from study_agent import config, db, rag
from study_agent.agent import make_agent, mcp_tools
from study_agent.tools import Grade, Question, Quiz, Topic, build_tools, plan_days


@pytest.fixture(autouse=True)
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setenv("STUDY_STORAGE", str(tmp_path / "storage"))


class StubLLM:
    def with_structured_output(self, schema, **kwargs):
        value = (Grade(score=0.4, feedback="ok") if schema is Grade else
                 Quiz(questions=[Question(question="Q?", answer="A", source="s")]))
        return type("Structured", (), {"invoke": lambda self, _: value})()


@pytest.fixture
def tools(tmp_path):
    folder = tmp_path / "lectures"
    folder.mkdir()
    (folder / "sample.md").write_text("K-means groups points around centroids. " * 60)
    embeddings = DeterministicFakeEmbedding(size=32)
    assert rag.ingest(folder, embeddings) > 1
    return {t.name: t for t in build_tools(StubLLM(), rag.open_store(embeddings))}


def test_search_shows_sources(tools):
    assert "sample.md" in tools["search_lectures"].invoke({"query": "k-means"})


def test_quiz_grade_record_report(tools):
    asked = tools["generate_quiz"].invoke({"topic": "KMeans", "count": 1})
    assert "answer" not in asked[0]
    result = tools["grade_answer"].invoke(
        {"question_id": asked[0]["question_id"], "student_answer": "centroids"})
    assert db.weakness_report() == []
    tools["update_weakness_tracker"].invoke({"attempt_id": result["attempt_id"]})
    assert db.weakness_report() == [{"topic": "kmeans", "attempts": 1, "average": 0.4}]
    again = tools["update_weakness_tracker"].invoke({"attempt_id": result["attempt_id"]})
    assert "already recorded" in again


def test_bad_input_is_reported_not_raised(tools):
    assert "Unknown" in tools["grade_answer"].invoke({"question_id": 99, "student_answer": "x"})
    assert tools["calculator"].invoke({"expression": "(10-2)*3"}) == 24
    assert "Invalid" in tools["calculator"].invoke({"expression": "1/0"})
    assert "Only numbers" in tools["calculator"].invoke({"expression": "__import__('os')"})


def test_weak_topic_gets_more_time():
    plan = plan_days([Topic(name="weak", average=0.1), Topic(name="strong", average=0.9)], 5, 2)
    hours = {}
    for day in plan:
        assert sum(s["hours"] for s in day["sessions"]) <= 2.01
        for s in day["sessions"]:
            hours[s["topic"]] = hours.get(s["topic"], 0) + s["hours"]
    assert hours["weak"] > hours["strong"]


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


@pytest.mark.parametrize("decision,saved", [("approve", 1), ("reject", 0)])
def test_agent_confirms_before_mcp_write(decision, saved):
    async def scenario():
        plan = [{"day": 1, "sessions": [{"topic": "kmeans", "hours": 2}]}]
        llm = ToolFake(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "save_study_plan", "id": "1",
                                               "args": {"course": "ML", "plan": plan}}]),
            AIMessage(content="done")]))
        agent = make_agent(llm, await mcp_tools())
        settings = {"configurable": {"thread_id": decision}}
        first = await agent.ainvoke({"messages": [("user", "save my plan")]}, settings)
        assert first["__interrupt__"]
        await agent.ainvoke(Command(resume={"decisions": [{"type": decision}]}), settings)

    asyncio.run(scenario())
    with db.connect() as con:
        assert con.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == saved


class Broken(ToolFake):
    def _generate(self, *args, **kwargs):
        raise RuntimeError("429 rate limit")


def test_fallback_model_takes_over():
    async def scenario():
        backup = ToolFake(messages=iter([AIMessage(content="from backup")]))
        agent = make_agent(Broken(messages=iter([])), [], fallbacks=[backup])
        return await agent.ainvoke({"messages": [("user", "hi")]},
                                   {"configurable": {"thread_id": "f"}})

    assert asyncio.run(scenario())["messages"][-1].text == "from backup"
