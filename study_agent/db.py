"""SQLite state shared by the agent's tools and the MCP server."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions(
    id INTEGER PRIMARY KEY, topic TEXT, question TEXT, answer TEXT, source TEXT);
CREATE TABLE IF NOT EXISTS attempts(
    id INTEGER PRIMARY KEY, question_id INTEGER, student_answer TEXT,
    score REAL, feedback TEXT, recorded INTEGER DEFAULT 0, created TEXT);
CREATE TABLE IF NOT EXISTS plans(
    id INTEGER PRIMARY KEY, course TEXT, plan TEXT, created TEXT);
"""


@contextmanager
def connect():
    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.STORAGE_DIR / "study.db")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def weakness_report() -> list[dict]:
    """Average score per topic over recorded attempts, weakest first."""
    with connect() as con:
        rows = con.execute(
            "SELECT q.topic topic, COUNT(*) attempts, ROUND(AVG(a.score), 2) average "
            "FROM attempts a JOIN questions q ON q.id = a.question_id "
            "WHERE a.recorded = 1 GROUP BY q.topic ORDER BY average"
        ).fetchall()
    return [dict(r) for r in rows]


def quiz_history(limit: int = 20) -> list[dict]:
    with connect() as con:
        rows = con.execute(
            "SELECT q.topic, q.question, a.score, a.created FROM attempts a "
            "JOIN questions q ON q.id = a.question_id "
            "WHERE a.recorded = 1 ORDER BY a.id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def save_plan(course: str, plan: list[dict]) -> int:
    with connect() as con:
        cur = con.execute(
            "INSERT INTO plans(course, plan, created) VALUES(?,?,?)",
            (course, json.dumps(plan, ensure_ascii=False), datetime.now().isoformat()),
        )
        return cur.lastrowid
