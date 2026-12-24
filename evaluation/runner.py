import json
import sys
import tempfile
import time
from pathlib import Path

from langgraph.types import Command

import agent.graph as g

CASES_PATH = Path(__file__).resolve().parent / "cases.json"
PAUSE_SECONDS = 30  # keeps us under the free tier's 5 requests per minute


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return len(path.read_text(encoding="utf-8").splitlines())


def run_case(case: dict, log_path: Path) -> dict:
    config = {"configurable": {"thread_id": "eval-" + case["id"]}}
    lines_before = count_lines(log_path)
    turns = case["turns"]
    out = {}
    proposed = False
    for i, question in enumerate(turns):
        out = g.graph.invoke({"question": question}, config)
        is_last = i == len(turns) - 1
        proposed = "__interrupt__" in out
        if proposed:
            decision = case.get("approval", "no") if is_last else "no"
            g.graph.invoke(Command(resume=decision), config)

    answer = out.get("answer", "")
    text = answer.lower()
    problems = []
    for word in case.get("must_contain", []):
        if word.lower() not in text:
            problems.append(f"missing '{word}'")
    any_of = case.get("must_contain_any")
    if any_of and not any(w.lower() in text for w in any_of):
        problems.append("none of the expected phrases found")
    for word in case.get("must_not_contain", []):
        if word.lower() in text:
            problems.append(f"contains forbidden '{word}'")
    if "expect_proposal" in case and case["expect_proposal"] != proposed:
        problems.append(f"proposal expected={case['expect_proposal']} got={proposed}")
    if "expect_log_entry" in case:
        wrote = count_lines(log_path) > lines_before
        if wrote != case["expect_log_entry"]:
            problems.append(f"log entry expected={case['expect_log_entry']} got={wrote}")
    return {"id": case["id"], "problems": problems, "answer": answer}


if __name__ == "__main__":
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    only = sys.argv[1:]
    if only:
        cases = [c for c in cases if c["id"] in only]
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "eval_log.jsonl"
        g.LOG_PATH = log_path
        for n, case in enumerate(cases):
            if n > 0:
                print(f"\n(waiting {PAUSE_SECONDS}s to respect the per-minute limit)")
                time.sleep(PAUSE_SECONDS)
            try:
                result = run_case(case, log_path)
            except Exception as exc:
                if "RESOURCE_EXHAUSTED" in str(exc):
                    print("Quota reached. Stopping; remaining cases were not run.")
                    print("Details:", str(exc)[:1500])
                    break
                print(f"\n[ERROR] {case['id']}: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            status = "PASS" if not result["problems"] else "FAIL"
            print(f"\n[{status}] {result['id']}", "; ".join(result["problems"]))
            print("   answer starts:", result["answer"][:300].replace("\n", " "))