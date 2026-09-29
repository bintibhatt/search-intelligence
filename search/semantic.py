import numpy as np
from typing import List, Optional, Union
from nlp.embeddings import EmbeddingEngine, compute_cosine_similarity
from nlp.preprocessing import split_sentences
from retrieval.vector_store import InMemoryVectorStore, SearchResult


def search_sentences_semantic(
    text: str,
    keywords_or_query: Union[str, List[str]],
    threshold: float = 0.45,
    top_k: Optional[int] = None
) -> List[dict]:
    """
    Sentence-level semantic search across a given text block.
    Modernizes the original SBERT search by using the unified EmbeddingEngine
    and explicit cosine similarity calculation.
    
    Args:
        text: Input paragraph or text block.
        keywords_or_query: Query string or list of keyword strings.
        threshold: Minimum cosine similarity score threshold.
        top_k: Maximum number of top sentences to return (optional).
        
    Returns:
        List of dicts containing sentence text and similarity score.
    """
    sentences = split_sentences(text)
    if not sentences:
        return []

    query_str = (
        " ".join(keywords_or_query)
        if isinstance(keywords_or_query, list)
        else str(keywords_or_query)
    ).strip()

    if not query_str:
        return []

    engine = EmbeddingEngine()
    query_emb = engine.encode([query_str])
    sentence_embs = engine.encode(sentences)

    scores = compute_cosine_similarity(query_emb, sentence_embs)

    results = []
    for sentence, score in zip(sentences, scores):
        if score >= threshold:
            results.append({
                "sentence": sentence,
                "score": round(float(score), 4)
            })

    # Sort descending by score
    results.sort(key=lambda x: x["score"], reverse=True)

    if top_k is not None and top_k > 0:
        results = results[:top_k]

    return results


def search_vector_store(
    query: str,
    vector_store: InMemoryVectorStore,
    top_k: int = 5,
    threshold: float = 0.0
) -> List[SearchResult]:
    """
    Document chunk-level semantic retrieval.
    
    Pipeline:
        User Query -> Query Embedding -> In-Memory Vector Search -> Cosine Similarity -> Top-K Results
    """
    clean_query = query.strip()
    if not clean_query or vector_store.get_chunk_count() == 0:
        return []

    engine = EmbeddingEngine()
    query_vector = engine.encode([clean_query])

    return vector_store.search(
        query_embedding=query_vector,
        top_k=top_k,
        score_threshold=threshold
    )
