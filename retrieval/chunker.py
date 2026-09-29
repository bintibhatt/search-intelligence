from dataclasses import dataclass, field
from typing import List, Optional
from ingestion.loader import Document


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    source: str
    chunk_index: int
    text: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "text": self.text,
            "metadata": self.metadata,
        }


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    document_id: str = "doc_0",
    source: str = "source.txt",
    extra_metadata: Optional[dict] = None
) -> List[Chunk]:
    """
    Sliding window chunking algorithm with character-based size and overlap.
    Preserves word boundaries near window edges when possible to avoid truncated tokens.
    
    Args:
        text: The normalized document text to chunk.
        chunk_size: Target maximum characters per chunk (default: 500).
        overlap: Number of characters to overlap across consecutive chunks (default: 50).
        document_id: Identifier of the originating document.
        source: Name or URI of the source document.
        extra_metadata: Additional metadata dictionary to propagate.
        
    Returns:
        List of Chunk objects containing text, indices, and origin metadata.
    """
    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0:
        raise ValueError("overlap cannot be negative.")
    if overlap >= chunk_size:
        raise ValueError("overlap must be strictly less than chunk_size.")

    cleaned_text = text.strip()
    total_length = len(cleaned_text)
    step = chunk_size - overlap

    chunks: List[Chunk] = []
    start = 0
    chunk_index = 0

    while start < total_length:
        end = min(start + chunk_size, total_length)

        # If not at the very end of text, try not to split a word in the middle
        if end < total_length:
            # Look back up to 40 characters for whitespace boundary
            boundary_window = cleaned_text[start:end]
            last_space = boundary_window.rfind(" ")
            if last_space > chunk_size - 60:
                end = start + last_space

        chunk_content = cleaned_text[start:end].strip()

        if chunk_content:
            meta = {
                "start_char": start,
                "end_char": end,
                "char_length": len(chunk_content),
            }
            if extra_metadata:
                meta.update(extra_metadata)

            chunk_obj = Chunk(
                chunk_id=f"{document_id}_c{chunk_index}",
                document_id=document_id,
                source=source,
                chunk_index=chunk_index,
                text=chunk_content,
                metadata=meta,
            )
            chunks.append(chunk_obj)
            chunk_index += 1

        if end >= total_length:
            break

        # Move forward by step size, ensuring forward progress
        next_start = start + step
        if next_start <= start or next_start >= end:
            start = end
        else:
            start = next_start

    return chunks


def chunk_document(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 50
) -> List[Chunk]:
    """
    Split an ingested Document into structured chunks with full source metadata.
    """
    return chunk_text(
        text=document.content,
        chunk_size=chunk_size,
        overlap=overlap,
        document_id=document.document_id,
        source=document.source,
        extra_metadata=document.metadata,
    )
