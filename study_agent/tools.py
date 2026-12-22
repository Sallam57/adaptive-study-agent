"""The team's custom tools."""
import ast
import operator
from datetime import datetime

from langchain_core.tools import ToolException, tool
from pydantic import BaseModel, Field

from . import config, db


class Question(BaseModel):
    question: str
    answer: str = Field(description="Model answer based only on the excerpts")
    source: str = Field(description="Source label of the excerpt used")


class Quiz(BaseModel):
    questions: list[Question]


class Grade(BaseModel):
    score: float = Field(ge=0, le=1)
    feedback: str


class SearchInput(BaseModel):
    query: str = Field(min_length=2, description="What to look for in the lectures")


class QuizInput(BaseModel):
    topic: str = Field(min_length=2, description="Short topic name, reused across quizzes")
    count: int = Field(default=3, ge=1, le=5)


class GradeInput(BaseModel):
    question_id: int
    student_answer: str = Field(min_length=1, description="The student's own words")


class RecordInput(BaseModel):
    attempt_id: int


class Topic(BaseModel):
    name: str
    average: float | None = Field(default=None, ge=0, le=1, description="None if never quizzed")


class PlanInput(BaseModel):
    topics: list[Topic] = Field(min_length=1)
    days: int = Field(ge=1, le=120)
    hours_per_day: float = Field(gt=0, le=16)


def plan_days(topics: list[Topic], days: int, hours_per_day: float) -> list[dict]:
    """Give each topic a share of half-hour blocks proportional to how weak it is."""
    weights = [1.1 - (0.5 if t.average is None else t.average) for t in topics]
    per_day = max(1, int(hours_per_day * 2))
    total = days * per_day
    shares = [total * w / sum(weights) for w in weights]
    blocks = [int(x) for x in shares]
    by_remainder = sorted(range(len(topics)), key=lambda i: blocks[i] - shares[i])
    for i in by_remainder[:total - sum(blocks)]:
        blocks[i] += 1
    queue = sorted(([t.name, n] for t, n in zip(topics, blocks) if n), key=lambda item: -item[1])
    plan = []
    for day in range(1, days + 1):
        free, sessions = per_day, []
        while queue and free:
            used = min(free, queue[0][1])
            sessions.append({"topic": queue[0][0], "hours": used / 2})
            free -= used
            queue[0][1] -= used
            if not queue[0][1]:
                queue.pop(0)
        plan.append({"day": day, "sessions": sessions})
    return plan


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
             ast.Div: operator.truediv, ast.USub: operator.neg}


def evaluate_expression(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](evaluate_expression(node.left), evaluate_expression(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](evaluate_expression(node.operand))
    raise ToolException("Only numbers and + - * / are allowed.")


def build_tools(llm, store, fallbacks: list | None = None) -> list:
    models = [llm, *(config.get_fallbacks() if fallbacks is None else fallbacks)]

    def ask(schema, text: str):
        """Structured answer from the first model that gives a valid one."""
        error = None
        for model in models:
            try:
                result = model.with_structured_output(schema, method="function_calling").invoke(text)
                if result is not None:
                    return result
            except Exception as failure:
                error = failure
        raise ToolException(f"No model could answer: {error}")

    def retrieve(query: str) -> str:
        docs = store.similarity_search(query, k=config.TOP_K)
        if not docs:
            raise ToolException("No lecture content found. Tell the student; do not invent an answer.")
        return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)

    @tool(args_schema=SearchInput)
    def search_lectures(query: str) -> str:
        """Search the course lectures. Returns excerpts, each with its source label."""
        return retrieve(query)

    @tool(args_schema=QuizInput)
    def generate_quiz(topic: str, count: int = 3) -> list[dict]:
        """Create quiz questions on a topic from the lectures. Answers stay hidden."""
        quiz = ask(Quiz, config.prompt("quiz").format(
            count=count, topic=topic, excerpts=retrieve(topic)))
        if not quiz.questions:
            raise ToolException("No questions were generated. Try a more specific topic.")
        asked = []
        with db.connect() as con:
            for q in quiz.questions[:count]:
                cur = con.execute(
                    "INSERT INTO questions(topic, question, answer, source) VALUES(?,?,?,?)",
                    (topic.strip().lower(), q.question, q.answer, q.source))
                asked.append({"question_id": cur.lastrowid, "question": q.question, "source": q.source})
        return asked

    @tool(args_schema=GradeInput)
    def grade_answer(question_id: int, student_answer: str) -> dict:
        """Grade the student's answer to a quiz question. Does not save to the tracker."""
        with db.connect() as con:
            row = con.execute("SELECT * FROM questions WHERE id=?", (question_id,)).fetchone()
        if row is None:
            raise ToolException(f"Unknown question_id {question_id}.")
        grade = ask(Grade, config.prompt("grade").format(
            question=row["question"], answer=row["answer"], student_answer=student_answer))
        with db.connect() as con:
            cur = con.execute(
                "INSERT INTO attempts(question_id, student_answer, score, feedback, created) "
                "VALUES(?,?,?,?,?)",
                (question_id, student_answer, grade.score, grade.feedback, datetime.now().isoformat()))
        return {"attempt_id": cur.lastrowid, "score": grade.score,
                "feedback": grade.feedback, "source": row["source"]}

    @tool(args_schema=RecordInput)
    def update_weakness_tracker(attempt_id: int) -> str:
        """Save a graded attempt to the student's weakness record. Needs confirmation."""
        with db.connect() as con:
            changed = con.execute(
                "UPDATE attempts SET recorded=1 WHERE id=? AND recorded=0", (attempt_id,)).rowcount
        if not changed:
            raise ToolException(f"Attempt {attempt_id} does not exist or is already recorded.")
        return f"Attempt {attempt_id} recorded."

    @tool(args_schema=PlanInput)
    def build_study_plan(topics: list[Topic], days: int, hours_per_day: float) -> list[dict]:
        """Split the remaining days across topics, giving weak topics more time."""
        return plan_days(topics, days, hours_per_day)

    @tool
    def calculator(expression: str) -> float:
        """Evaluate arithmetic with + - * / and parentheses, e.g. '(10-2)*3'."""
        try:
            return evaluate_expression(ast.parse(expression, mode="eval").body)
        except (SyntaxError, ZeroDivisionError) as error:
            raise ToolException(f"Invalid expression: {error}") from error

    tools = [search_lectures, generate_quiz, grade_answer, update_weakness_tracker,
             build_study_plan, calculator]
    for t in tools:
        t.handle_tool_error = True
        t.handle_validation_error = True
    return tools
