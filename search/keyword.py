import re


def search_sentences_without_lemmatizer(text, keywords):
    # Split the text into sentences
    sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?)\s', text)

    # Initialize a list to store the sentences containing the keywords
    sentences_with_keywords = []

    for sentence in sentences:
        # Tokenize the sentence into words
        tokens = re.findall(r'\b\w+\b', sentence.lower())

        # Check if any of the keywords are present in the sentence
        if any(keyword.lower() in tokens for keyword in keywords):
            sentences_with_keywords.append(sentence)

    return sentences_with_keywords


def search_chunks_without_lemmatizer(chunks: list[dict], keywords: list[str]) -> list[dict]:
    """
    Search across document chunks using exact keyword matching.
    
    Args:
        chunks: List of chunk dicts (each having 'text', 'source', 'chunk_index', etc.)
        keywords: Query keywords
        
    Returns:
        List of matching chunks sorted by keyword frequency / match ratio.
    """
    cleaned_keywords = [k.strip().lower() for k in keywords if k.strip()]
    if not chunks or not cleaned_keywords:
        return []

    results = []
    for chunk in chunks:
        chunk_text = chunk.get("text", "")
        tokens = set(re.findall(r'\b\w+\b', chunk_text.lower()))

        matched_count = sum(1 for kw in cleaned_keywords if kw in tokens)
        if matched_count > 0:
            score = round(matched_count / max(len(cleaned_keywords), 1), 4)
            match_res = dict(chunk)
            match_res["score"] = score
            results.append(match_res)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results
