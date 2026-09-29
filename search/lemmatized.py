import re
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag
from nltk.stem import WordNetLemmatizer
from nlp.preprocessing import get_wordnet_pos, lemmatize_keywords

_lemmatizer = WordNetLemmatizer()


def search_sentences_with_lemmatizer(text: str, keywords: list[str]) -> list[str]:
    """
    Search for sentences matching any of the lemmatized keywords.
    Preserves the original matching behavior while utilizing centralized NLP preprocessing.
    """
    if not text or not keywords:
        return []

    sentences = []
    # Split the paragraph into sentences by punctuation
    sentence_list = re.split(r'[.!?]+', text)

    # Lemmatize query keywords
    cleaned_keywords = [k.strip() for k in keywords if k.strip()]
    if not cleaned_keywords:
        return []
    lemmatized_keywords = lemmatize_keywords(cleaned_keywords)

    for sentence in sentence_list:
        sentence = sentence.strip()
        if not sentence:
            continue

        # Tokenize and POS-tag sentence
        tokens = word_tokenize(sentence)
        tagged_tokens = pos_tag(tokens)
        lemmatized_tokens = [
            _lemmatizer.lemmatize(token, get_wordnet_pos(pos))
            for token, pos in tagged_tokens
        ]
        lemmatized_sentence = " ".join(lemmatized_tokens)

        # Check if any lemmatized keyword occurs in lemmatized sentence
        if any(keyword.lower() in lemmatized_sentence.lower() for keyword in lemmatized_keywords):
            sentences.append(sentence)

    return sentences


def search_chunks_with_lemmatizer(chunks: list[dict], keywords: list[str]) -> list[dict]:
    """
    Apply lemmatized search across document chunks.
    
    Args:
        chunks: List of chunk dicts (each having 'text', 'source', 'chunk_index', etc.)
        keywords: Query keywords
        
    Returns:
        Filtered list of chunks that contain root-word matches, with matching scores.
    """
    cleaned_keywords = [k.strip() for k in keywords if k.strip()]
    if not chunks or not cleaned_keywords:
        return []

    lemmatized_keywords = lemmatize_keywords(cleaned_keywords)
    results = []

    for chunk in chunks:
        chunk_text = chunk.get("text", "")
        tokens = word_tokenize(chunk_text)
        tagged_tokens = pos_tag(tokens)
        lemmatized_tokens = [
            _lemmatizer.lemmatize(token, get_wordnet_pos(pos))
            for token, pos in tagged_tokens
        ]
        lemmatized_chunk_str = " ".join(lemmatized_tokens).lower()

        # Count match hits
        match_count = sum(1 for kw in lemmatized_keywords if kw.lower() in lemmatized_chunk_str)
        if match_count > 0:
            score = round(match_count / max(len(lemmatized_keywords), 1), 4)
            match_res = dict(chunk)
            match_res["score"] = score
            results.append(match_res)

    results.sort(key=lambda x: x["score"], reverse=True)
    return results
