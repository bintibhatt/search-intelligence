import re
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.tag import pos_tag

# Global lemmatizer instance
_lemmatizer = WordNetLemmatizer()


def normalize_text(text: str) -> str:
    """Normalize text by stripping extraneous whitespace and standardizing newlines."""
    if not text:
        return ""
    # Standardize line breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Replace tabs and excessive whitespace runs
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse multiple consecutive newlines to at most two
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """
    Split text into sentences using regex boundary detection.
    Preserves abbreviations and periods within words where possible.
    """
    if not text:
        return []
    # Regex split matching sentence-ending punctuation followed by whitespace
    raw_sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=[.!?])\s+', text.strip())
    # Filter empty results and strip whitespace
    return [s.strip() for s in raw_sentences if s.strip()]


def get_wordnet_pos(tag: str):
    """Map POS tag to first character lemmatize() accepts."""
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN


def lemmatize_text(text: str) -> str:
    """Lemmatize all tokens in a text string based on their Part-of-Speech."""
    if not text:
        return ""
    tokens = word_tokenize(text)
    tagged_tokens = pos_tag(tokens)
    lemmatized = [_lemmatizer.lemmatize(token, get_wordnet_pos(tag)) for token, tag in tagged_tokens]
    return " ".join(lemmatized)


def lemmatize_keywords(keywords: list[str]) -> list[str]:
    """Lemmatize a list of keyword strings using POS-aware WordNet lemmatization."""
    lemmatized_keywords = []
    for keyword in keywords:
        tokens = word_tokenize(keyword)
        tagged_tokens = pos_tag(tokens)
        lemmatized_tokens = [_lemmatizer.lemmatize(token, get_wordnet_pos(tag)) for token, tag in tagged_tokens]
        lemmatized_keyword = " ".join(lemmatized_tokens)
        lemmatized_keywords.append(lemmatized_keyword)
    return lemmatized_keywords
