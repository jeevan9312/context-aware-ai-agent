from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict):
    proposal: str
    decision: str
    result: str


def propose(state: State) -> dict:
    return {"proposal": "Escalate T-104 (forecast output format spec) to Asha"}


def approval(state: State) -> dict:
    decision = interrupt(
        {"proposal": state["proposal"], "question": "Approve? (yes/no)"}
    )
    return {"decision": decision}


def record(state: State) -> dict:
    if state["decision"] == "yes":
        return {"result": "RECORDED: " + state["proposal"]}
    return {"result": "REJECTED: nothing was recorded"}


builder = StateGraph(State)
builder.add_node("propose", propose)
builder.add_node("approval", approval)
builder.add_node("record", record)
builder.add_edge(START, "propose")
builder.add_edge("propose", "approval")
builder.add_edge("approval", "record")
builder.add_edge("record", END)

graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "demo-1"}}
    first = graph.invoke({"proposal": "", "decision": "", "result": ""}, config)
    print("PAUSED:", first.get("__interrupt__"))
    answer = input("Approve? (yes/no): ").strip().lower()
    final = graph.invoke(Command(resume=answer), config)
    print(final["result"])