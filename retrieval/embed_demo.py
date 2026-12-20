import math

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ingestion.chunker import chunk_documents
from ingestion.loader import load_documents

load_dotenv()

QUERY = "What is the project budget?"


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

    chunk_vectors = embeddings.embed_documents([c.page_content for c in chunks])
    query_vector = embeddings.embed_query(QUERY)
    print("vector length:", len(query_vector))

    scored = sorted(
        zip(chunks, chunk_vectors),
        key=lambda pair: cosine(query_vector, pair[1]),
        reverse=True,
    )
    for chunk, vec in scored[:4]:
        m = chunk.metadata
        print(round(cosine(query_vector, vec), 3), m["source"], m.get("section", "-"), m["doc_date"])