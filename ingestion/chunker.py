from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from ingestion.loader import load_documents

HEADERS = [("#", "title"), ("##", "section")]
MIN_CHARS = 50  # drops chunks that are only a lone heading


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
            chunks.append(piece)
    return chunks


if __name__ == "__main__":
    chunks = chunk_documents(load_documents())
    print(len(chunks), "chunks")
    for c in chunks:
        print(c.metadata.get("source"), "|", c.metadata.get("section", "-"), "|", len(c.page_content))