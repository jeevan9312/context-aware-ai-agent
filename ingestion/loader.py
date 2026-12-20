import re
from pathlib import Path

from langchain_core.documents import Document

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")


def find_doc_date(text: str) -> str:
    """Prefer 'Last updated'; otherwise use the latest '## Meeting <date>' heading."""
    match = re.search(r"Last updated:\s*(\d{4}-\d{2}-\d{2})", text)
    if match:
        return match.group(1)
    meetings = re.findall(r"^## Meeting (\d{4}-\d{2}-\d{2})", text, flags=re.MULTILINE)
    return max(meetings) if meetings else "unknown"


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    docs = []
    for path in sorted(data_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(
            Document(
                page_content=text,
                metadata={"source": path.name, "doc_date": find_doc_date(text)},
            )
        )
    return docs


if __name__ == "__main__":
    for doc in load_documents():
        print(doc.metadata, "-", len(doc.page_content), "characters")