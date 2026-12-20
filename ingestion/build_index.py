import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ingestion.chunker import chunk_documents
from ingestion.loader import load_documents

load_dotenv()

PERSIST_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION = "project_docs"
EMBEDDING_MODEL = "gemini-embedding-001"


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def build_index() -> Chroma:
    if PERSIST_DIR.exists():
        shutil.rmtree(PERSIST_DIR)  # rebuild from scratch, so no duplicates
    chunks = chunk_documents(load_documents())
    return Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION,
        persist_directory=str(PERSIST_DIR),
    )


if __name__ == "__main__":
    store = build_index()
    results = store.similarity_search_with_score("What is the project budget?", k=4)
    for doc, score in results:
        m = doc.metadata
        print(round(score, 3), m["source"], m.get("section", "-"), m["chunk_date"])