import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from ingestion.loader import load_documents

HEADERS = [("#", "title"), ("##", "section")]
MIN_CHARS = 50  # drops chunks that are only a lone heading
MEETING_RE = re.compile(r"Meeting (\d{4}-\d{2}-\d{2})")


def chunk_documents(docs: list[Document]) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS, strip_headers=False
    )
    chunks = []
    for doc in docs:
        for piece in splitter.split_text(doc.page_content):
            if len(piece.page_content.strip()) < MIN_CHARS:
                continue
            piece.metadata = {**doc.metadata, **piece.metadata}
            found = MEETING_RE.search(piece.metadata.get("section", ""))
            piece.metadata["chunk_date"] = (
                found.group(1) if found else doc.metadata["doc_date"]
            )
            chunks.append(piece)
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    print(len(chunks), "chunks")
    for c in chunks:
        m = c.metadata
        print(m["source"], "|", m.get("section", "-"), "|", m["chunk_date"], "|", len(c.page_content))