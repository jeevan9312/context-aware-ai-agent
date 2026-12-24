import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, interrupt
from pydantic import BaseModel

from ingestion.build_index import COLLECTION, PERSIST_DIR, get_embeddings
from retrieval.answer import SYSTEM, format_context

load_dotenv()

LOG_PATH = Path(__file__).resolve().parent.parent / "actions_log.jsonl"
HISTORY_TURNS = 3
ANSWER_CHARS_IN_HISTORY = 700

REWRITE_PROMPT = """Rewrite the user's latest question as a standalone question,
using the conversation so far to resolve references like "it", "that task" or
"the blocked one". Keep task IDs, names and dates. Output only the question."""

PROPOSAL_RULES = """

Besides the answer, fill in the proposal fields:
- Set has_action to true only when the question is about status, delays, risks,
  priorities or next steps, AND the context supports ONE concrete follow-up
  action about ONE specific task (for example escalating it or scheduling a
  follow-up). Otherwise set has_action to false and leave task_id, action and
  reason empty.
- task_id must be an ID (like T-104) that appears in the context.
- In the reason, state the date of the record the claim is based on (for
  example "as of the 2026-12-08 tracker"), because records may be out of date.
"""


class AgentOutput(BaseModel):
    answer: str
    has_action: bool
    task_id: str
    action: str
    reason: str


class State(TypedDict):
    question: str
    standalone: str
    history: list[str]
    context: str
    sources: list[str]
    answer: str
    proposal: dict
    decision: str
    result: str


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))


def rewrite(state: State) -> dict:
    history = state.get("history", [])
    if not history:
        return {"standalone": state["question"]}
    reply = get_llm().invoke(
        [
            ("system", REWRITE_PROMPT),
            (
                "human",
                "Conversation so far:\n"
                + "\n\n".join(history)
                + f"\n\nLatest question: {state['question']}",
            ),
        ]
    )
    return {"standalone": reply.text.strip()}


def retrieve(state: State) -> dict:
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(PERSIST_DIR),
    )
    docs = store.similarity_search(state["standalone"], k=6)
    sources = [
        f"{d.metadata['source']} | {d.metadata.get('section', '-')} | {d.metadata['chunk_date']}"
        for d in docs
    ]
    return {"context": format_context(docs), "sources": sources}


def answer_node(state: State) -> dict:
    llm = get_llm().with_structured_output(AgentOutput)
    system = (SYSTEM + PROPOSAL_RULES).format(today=date.today().isoformat())
    result = llm.invoke(
        [
            ("system", system),
            ("human", f"Context:\n{state['context']}\n\nQuestion: {state['standalone']}"),
        ]
    )
    if result is None:
        return {"answer": "The model returned no usable answer. Please try again.", "proposal": {}}
    proposal = {}
    if result.has_action and result.task_id and result.task_id in state["context"]:
        proposal = {
            "has_action": True,
            "task_id": result.task_id,
            "action": result.action,
            "reason": result.reason,
        }
    turn = f"Q: {state['question']}\nA: {result.answer[:ANSWER_CHARS_IN_HISTORY]}"
    history = (state.get("history", []) + [turn])[-HISTORY_TURNS:]
    return {"answer": result.answer, "proposal": proposal, "history": history}


def route(state: State) -> str:
    return "approval" if state["proposal"] else END


def approval(state: State) -> dict:
    decision = interrupt(
        {"proposal": state["proposal"], "question": "Approve? (yes/no)"}
    )
    return {"decision": decision}


def record(state: State) -> dict:
    if state["decision"] != "yes":
        return {"result": "REJECTED: nothing was recorded"}
    entry = {
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
        "question": state["question"],
        "standalone_question": state["standalone"],
        "proposal": state["proposal"],
        "sources": state["sources"],
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"result": "RECORDED to actions_log.jsonl"}


def is_transient(exc: Exception) -> bool:
    text = str(exc)
    return "UNAVAILABLE" in text or "disconnected" in text.lower()


LLM_RETRY = RetryPolicy(max_attempts=3, initial_interval=5.0, retry_on=is_transient)

builder = StateGraph(State)
builder.add_node("rewrite", rewrite, retry_policy=LLM_RETRY)
builder.add_node("retrieve", retrieve)
builder.add_node("answer", answer_node, retry_policy=LLM_RETRY)
builder.add_node("approval", approval)
builder.add_node("record", record)
builder.add_edge(START, "rewrite")
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "answer")
builder.add_conditional_edges("answer", route, {"approval": "approval", END: END})
builder.add_edge("approval", "record")
builder.add_edge("record", END)

graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "session-1"}}
    print("Ask about the project. Type 'quit' to exit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        try:
            out = graph.invoke({"question": question}, config)
        except Exception as exc:
            if "RESOURCE_EXHAUSTED" in str(exc):
                print("\nFree-tier daily quota reached for this model. Try again after it resets.")
                break
            raise
        print("\n(searching for: " + out["standalone"] + ")")
        print("\nASSISTANT:\n" + out["answer"])
        if "__interrupt__" in out:
            p = out["__interrupt__"][0].value["proposal"]
            print("\nPROPOSED ACTION:", p["task_id"], "-", p["action"])
            print("REASON:", p["reason"])
            decision = input("Approve? (yes/no): ").strip().lower()
            print(graph.invoke(Command(resume=decision), config)["result"])
        else:
            print("\nNo action proposed.")