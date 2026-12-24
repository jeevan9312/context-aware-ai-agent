import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document
from langgraph.types import Command

import agent.graph as g

DOCS = [
    Document(
        page_content=(
            "| T-104 | Forecast output format spec | Meera | 2026-12-08 | Overdue, not shared yet |\n"
            "| T-106 | Store dashboard UI | Karan | 2026-12-14 | In progress (50 percent) |"
        ),
        metadata={"source": "task_updates.md", "chunk_date": "2026-12-08"},
    )
]


class FakeChroma:
    def __init__(self, *args, **kwargs):
        pass

    def similarity_search(self, query, k=6):
        return DOCS


class FakeStructured:
    def __init__(self, output):
        self.output = output

    def invoke(self, messages):
        return self.output


class FakeLLM:
    def __init__(self, output):
        self.output = output

    def with_structured_output(self, schema):
        return FakeStructured(self.output)

    def invoke(self, messages):
        return SimpleNamespace(text="Who owns T-106 and when is it due?")


def install(output):
    g.Chroma = FakeChroma
    g.get_embeddings = lambda: None
    g.get_llm = lambda: FakeLLM(output)


def action_output(task_id="T-104"):
    return g.AgentOutput(
        answer="T-104 is overdue [task_updates.md, -, 2026-12-08].",
        has_action=True,
        task_id=task_id,
        action="Follow up with Meera",
        reason="As of the 2026-12-08 tracker, T-104 was overdue",
    )


def no_action_output():
    return g.AgentOutput(
        answer="T-106 is owned by Karan, due 2026-12-14 [task_updates.md, -, 2026-12-08].",
        has_action=False,
        task_id="",
        action="",
        reason="",
    )


def cfg(name):
    return {"configurable": {"thread_id": "offline-" + name}}


def test_approve_records(tmp):
    install(action_output())
    log = tmp / "approve.jsonl"
    g.LOG_PATH = log
    out = g.graph.invoke({"question": "Which tasks are delayed?"}, cfg("approve"))
    assert "__interrupt__" in out, "expected a proposal"
    result = g.graph.invoke(Command(resume="yes"), cfg("approve"))
    assert result["result"].startswith("RECORDED"), result["result"]
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1, f"expected 1 log line, got {len(lines)}"
    entry = json.loads(lines[0])
    assert entry["proposal"]["task_id"] == "T-104"
    assert entry["sources"], "sources missing from log entry"


def test_reject_records_nothing(tmp):
    install(action_output())
    log = tmp / "reject.jsonl"
    g.LOG_PATH = log
    out = g.graph.invoke({"question": "Which tasks are delayed?"}, cfg("reject"))
    assert "__interrupt__" in out, "expected a proposal"
    result = g.graph.invoke(Command(resume="no"), cfg("reject"))
    assert result["result"].startswith("REJECTED"), result["result"]
    assert not log.exists() or log.read_text(encoding="utf-8") == ""


def test_invented_task_id_dropped(tmp):
    install(action_output("T-999"))
    g.LOG_PATH = tmp / "invented.jsonl"
    out = g.graph.invoke({"question": "Which tasks are delayed?"}, cfg("invented"))
    assert "__interrupt__" not in out, "an invented task ID must not reach approval"


def test_no_action_no_proposal(tmp):
    install(no_action_output())
    g.LOG_PATH = tmp / "noaction.jsonl"
    out = g.graph.invoke({"question": "Who owns T-106?"}, cfg("noaction"))
    assert "__interrupt__" not in out, "a lookup should not propose an action"


def test_followup_uses_history(tmp):
    install(no_action_output())
    g.LOG_PATH = tmp / "followup.jsonl"
    first = g.graph.invoke({"question": "What is the status of T-106?"}, cfg("followup"))
    assert first["standalone"] == "What is the status of T-106?", "first question must not be rewritten"
    second = g.graph.invoke({"question": "Who owns it and when is it due?"}, cfg("followup"))
    assert second["standalone"] == "Who owns T-106 and when is it due?", second["standalone"]
    assert len(second["history"]) == 2, f"expected 2 history turns, got {len(second['history'])}"


TESTS = [
    test_approve_records,
    test_reject_records_nothing,
    test_invented_task_id_dropped,
    test_no_action_no_proposal,
    test_followup_uses_history,
]

if __name__ == "__main__":
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        for test in TESTS:
            try:
                test(Path(tmp))
                print("PASS", test.__name__)
            except Exception as exc:
                failures += 1
                print("FAIL", test.__name__, "-", type(exc).__name__, exc)
    print(f"\n{len(TESTS) - failures}/{len(TESTS)} passed")