from collections.abc import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document


class TextLoader(BaseLoader):
    """Loader that loads documents from a text file."""

    def __init__(self, file_path: str):
        """Initialize with file path."""
        self.file_path = file_path

    def load(self) -> list[Document]:
        """Load the document from the text file."""
        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()
        return [Document(page_content=content, metadata={"source": self.file_path})]

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load the document from the text file."""
        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()
            yield Document(page_content=content, metadata={"source": self.file_path})
