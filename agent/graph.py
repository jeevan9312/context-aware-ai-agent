import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from ingestion.build_index import COLLECTION, PERSIST_DIR, get_embeddings
from retrieval.answer import SYSTEM, format_context

load_dotenv()

LOG_PATH = Path(__file__).resolve().parent.parent / "actions_log.jsonl"

PROPOSE_PROMPT = """You propose follow-up actions for a project manager.
Today's date is {today}.
Propose at most ONE concrete next action about ONE specific task, such as
escalating it, reassigning it or scheduling a follow-up. The task_id must be an
ID (like T-104) that appears in the context. If the context does not support
any action, set has_action to false and leave the other fields empty.
In the reason, state the date of the record the claim is based on (for example
"as of the 2026-12-08 tracker"), because records may be out of date."""


class Proposal(BaseModel):
    has_action: bool
    task_id: str
    action: str
    reason: str


class State(TypedDict):
    question: str
    context: str
    sources: list[str]
    answer: str
    proposal: dict
    decision: str
    result: str


def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.8-flash")


def retrieve(state: State) -> dict:
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(PERSIST_DIR),
    )
    docs = store.similarity_search(state["question"], k=6)
    sources = [
        f"{d.metadata['source']} | {d.metadata.get('section', '-')} | {d.metadata['chunk_date']}"
        for d in docs
    ]
    return {"context": format_context(docs), "sources": sources}


def answer_node(state: State) -> dict:
    reply = get_llm().invoke(
        [
            ("system", SYSTEM.format(today=date.today().isoformat())),
            ("human", f"Context:\n{state['context']}\n\nQuestion: {state['question']}"),
        ]
    )
    return {"answer": reply.text}


def propose(state: State) -> dict:
    structured = get_llm().with_structured_output(Proposal)
    p = structured.invoke(
        [
            ("system", PROPOSE_PROMPT.format(today=date.today().isoformat())),
            (
                "human",
                f"Context:\n{state['context']}\n\nQuestion: {state['question']}"
                f"\n\nAnswer given:\n{state['answer']}",
            ),
        ]
    )
    if p is None or not p.has_action or not p.task_id or p.task_id not in state["context"]:
        return {"proposal": {}}
    return {"proposal": p.model_dump()}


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
        "proposal": state["proposal"],
        "sources": state["sources"],
    }
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"result": "RECORDED to actions_log.jsonl"}


builder = StateGraph(State)
builder.add_node("retrieve", retrieve)
builder.add_node("answer", answer_node)
builder.add_node("propose", propose)
builder.add_node("approval", approval)
builder.add_node("record", record)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", "propose")
builder.add_conditional_edges("propose", route, {"approval": "approval", END: END})
builder.add_edge("approval", "record")
builder.add_edge("record", END)

graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Which tasks are delayed, and what should we prioritise?"
    config = {"configurable": {"thread_id": "run-1"}}
    first = graph.invoke({"question": question}, config)
    print("ANSWER:\n" + first["answer"])
    if "__interrupt__" in first:
        p = first["__interrupt__"][0].value["proposal"]
        print("\nPROPOSED ACTION:", p["task_id"], "-", p["action"])
        print("REASON:", p["reason"])
        decision = input("Approve? (yes/no): ").strip().lower()
        print(graph.invoke(Command(resume=decision), config)["result"])
    else:
        print("\nNo action proposed.")