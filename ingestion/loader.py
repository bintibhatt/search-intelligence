import os
import uuid
from dataclasses import dataclass, field
from typing import BinaryIO, Union
import pypdf
from nlp.preprocessing import normalize_text


@dataclass
class Document:
    document_id: str
    source: str
    content: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "source": self.source,
            "content": self.content,
            "metadata": self.metadata,
        }


class UnsupportedFormatError(ValueError):
    """Raised when an unsupported file format is provided."""
    pass


class IngestionError(Exception):
    """Raised when document ingestion or parsing fails."""
    pass


def load_text(file_source: Union[str, BinaryIO], filename: str = "document.txt") -> Document:
    """
    Extract, normalize, and load content from a plain text file or stream.
    """
    try:
        if isinstance(file_source, str):
            with open(file_source, "r", encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            source_name = os.path.basename(file_source)
        else:
            raw_bytes = file_source.read()
            # Attempt utf-8 decoding with fallback to latin-1
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw_text = raw_bytes.decode("latin-1", errors="replace")
            source_name = filename

        normalized = normalize_text(raw_text)
        doc_id = str(uuid.uuid4())[:8]

        return Document(
            document_id=doc_id,
            source=source_name,
            content=normalized,
            metadata={
                "format": "txt",
                "char_length": len(normalized),
                "word_count": len(normalized.split()),
            },
        )
    except Exception as e:
        raise IngestionError(f"Failed to ingest text file '{filename}': {str(e)}") from e


def load_pdf(file_source: Union[str, BinaryIO], filename: str = "document.pdf") -> Document:
    """
    Extract, normalize, and load content from a PDF file or stream using pypdf.
    """
    try:
        reader = pypdf.PdfReader(file_source)
        num_pages = len(reader.pages)
        page_texts = []

        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                page_texts.append(text)

        full_raw_text = "\n\n".join(page_texts)
        normalized = normalize_text(full_raw_text)

        if isinstance(file_source, str):
            source_name = os.path.basename(file_source)
        else:
            source_name = filename

        doc_id = str(uuid.uuid4())[:8]

        return Document(
            document_id=doc_id,
            source=source_name,
            content=normalized,
            metadata={
                "format": "pdf",
                "num_pages": num_pages,
                "char_length": len(normalized),
                "word_count": len(normalized.split()),
            },
        )
    except Exception as e:
        raise IngestionError(f"Failed to ingest PDF file '{filename}': {str(e)}") from e


def load_document(file_source: Union[str, BinaryIO], filename: str) -> Document:
    """
    Factory function to ingest and normalize supported documents (.txt and .pdf).
    """
    clean_name = filename.lower().strip()
    if clean_name.endswith(".txt"):
        return load_text(file_source, filename=filename)
    elif clean_name.endswith(".pdf"):
        return load_pdf(file_source, filename=filename)
    else:
        raise UnsupportedFormatError(
            f"Unsupported document format for '{filename}'. Only .txt and .pdf files are supported."
        )
