import sys
from datetime import date

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

from ingestion.build_index import COLLECTION, PERSIST_DIR, get_embeddings

load_dotenv()

SYSTEM = """You are a project operations assistant for the Retail AI-OS project.
Today's date is {today}.

Rules:
1. Answer ONLY from the context chunks provided. Do not use outside knowledge.
2. Cite every claim with its source in the form [file, section, date].
3. If chunks conflict, trust the one with the latest date and say that an older
   source is out of date.
4. Documents have their own last-updated dates. If a status could have changed
   since then, say how old the information is.
5. If the context does not contain the answer, say exactly what is missing.
   Do not guess.
"""


def format_context(docs) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        parts.append(
            f"[{i}] file={m['source']} | section={m.get('section', '-')} | date={m['chunk_date']}\n{d.page_content}"
        )
    return "\n\n".join(parts)


def answer(question: str, k: int = 6) -> str:
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=str(PERSIST_DIR),
    )
    docs = store.similarity_search(question, k=k)
    print("RETRIEVED:")
    for d in docs:
        print(" -", d.metadata["source"], "|", d.metadata.get("section", "-"))
    llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")
    reply = llm.invoke(
        [
            ("system", SYSTEM.format(today=date.today().isoformat())),
            ("human", f"Context:\n{format_context(docs)}\n\nQuestion: {question}"),
        ]
    )
    return reply.text


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the current budget for the project?"
    print("\nANSWER:\n" + answer(q))