import uuid

import streamlit as st
from langgraph.types import Command

from agent.graph import graph

st.set_page_config(page_title="Retail AI-OS assistant")
st.title("Retail AI-OS project assistant")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.pending = None

config = {"configurable": {"thread_id": st.session_state.thread_id}}

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources retrieved"):
                for s in m["sources"]:
                    st.write("- " + s)

pending = st.session_state.pending
if pending:
    st.warning("The assistant proposes an action and needs your approval.")
    st.write(f"**{pending['task_id']}**: {pending['action']}")
    st.caption("Reason: " + pending["reason"])
    approve, reject = st.columns(2)
    decision = None
    if approve.button("Approve"):
        decision = "yes"
    if reject.button("Reject"):
        decision = "no"
    if decision:
        result = graph.invoke(Command(resume=decision), config)["result"]
        st.session_state.messages.append({"role": "assistant", "content": "*" + result + "*"})
        st.session_state.pending = None
        st.rerun()

question = st.chat_input("Ask about the project", disabled=pending is not None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        with st.spinner("Searching the documents..."):
            out = graph.invoke({"question": question}, config)
    except Exception as exc:
        if "RESOURCE_EXHAUSTED" in str(exc):
            msg = "Free-tier quota reached for this model. Try again after it resets."
        else:
            msg = f"Something went wrong ({type(exc).__name__}). Please try again."
        st.session_state.messages.append({"role": "assistant", "content": msg})
        st.rerun()
    st.session_state.messages.append(
        {"role": "assistant", "content": out["answer"], "sources": out.get("sources", [])}
    )
    if "__interrupt__" in out:
        st.session_state.pending = out["__interrupt__"][0].value["proposal"]
    st.rerun()