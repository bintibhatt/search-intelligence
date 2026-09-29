import os
from typing import List
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename

from config import Config
from nlp.embeddings import EmbeddingEngine
from ingestion.loader import load_document, UnsupportedFormatError, IngestionError
from retrieval.chunker import chunk_document
from retrieval.vector_store import InMemoryVectorStore, SearchResult
from search.keyword import search_sentences_without_lemmatizer, search_chunks_without_lemmatizer
from search.lemmatized import search_sentences_with_lemmatizer, search_chunks_with_lemmatizer
from search.semantic import search_sentences_semantic, search_vector_store

app = Flask(__name__)
app.config.from_object(Config)

# Ensure upload directory exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Initialize singletons for embeddings and vector store
embedding_engine = EmbeddingEngine(model_name=app.config["EMBEDDING_MODEL_NAME"])
vector_store = InMemoryVectorStore()


def allowed_file(filename: str) -> bool:
    """Check if uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]


def index_document_content(doc):
    """Chunk, embed, and index a Document object into the in-memory vector store."""
    chunks = chunk_document(
        doc,
        chunk_size=app.config["CHUNK_SIZE"],
        overlap=app.config["CHUNK_OVERLAP"]
    )
    if not chunks:
        return 0

    chunk_texts = [c.text for c in chunks]
    embeddings = embedding_engine.encode(chunk_texts)
    vector_store.add(chunks, embeddings)
    return len(chunks)


def preload_default_sample():
    """Optionally preload sample test data if vector store is empty."""
    sample_path = os.path.join(os.path.dirname(__file__), "TestCases", "TestCase1.txt")
    if os.path.exists(sample_path) and vector_store.get_document_count() == 0:
        try:
            doc = load_document(sample_path, filename="TestCase1-TimeManagement.txt")
            index_document_content(doc)
        except Exception as e:
            app.logger.warning(f"Failed to preload sample document: {e}")


# Preload sample on startup
preload_default_sample()


@app.route("/")
def home():
    """Main search and document management interface."""
    return render_template(
        "index.html",
        active_page="search",
        indexed_docs=vector_store.list_documents(),
        total_chunks=vector_store.get_chunk_count(),
        search_executed=False,
        active_mode="doc"
    )


@app.route("/upload", methods=["POST"])
def upload_document():
    """Handle document file upload, text extraction, chunking, and embedding."""
    if "file" not in request.files:
        flash("No file part in the upload request.", "danger")
        return redirect(url_for("home"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file selected for upload.", "warning")
        return redirect(url_for("home"))

    if not allowed_file(file.filename):
        flash("Unsupported file format. Please upload a .txt or .pdf file.", "danger")
        return redirect(url_for("home"))

    safe_name = secure_filename(file.filename)
    try:
        # Load and parse document
        document = load_document(file.stream, filename=safe_name)

        if not document.content.strip():
            flash(f"Document '{safe_name}' is empty or contains no extractable text.", "warning")
            return redirect(url_for("home"))

        chunk_count = index_document_content(document)
        flash(
            f"Successfully indexed '{safe_name}' ({chunk_count} chunk{'s' if chunk_count != 1 else ''}).",
            "success"
        )
    except UnsupportedFormatError as e:
        flash(str(e), "danger")
    except IngestionError as e:
        flash(str(e), "danger")
    except Exception as e:
        flash(f"An unexpected error occurred while processing '{safe_name}': {str(e)}", "danger")

    return redirect(url_for("home"))


@app.route("/search_documents", methods=["POST"])
def search_documents():
    """Execute document collection search using Semantic, Keyword, or Lemmatized retrieval."""
    query = request.form.get("query", "").strip()
    method = request.form.get("method", "semantic").strip().lower()
    top_k_str = request.form.get("top_k", str(app.config["DEFAULT_TOP_K"]))

    try:
        top_k = int(top_k_str)
    except ValueError:
        top_k = app.config["DEFAULT_TOP_K"]

    if not query:
        flash("Please enter a query to search.", "warning")
        return redirect(url_for("home"))

    if vector_store.get_chunk_count() == 0:
        flash("No documents are indexed yet. Please upload a document or load sample docs first.", "warning")
        return redirect(url_for("home"))

    results = []
    chunk_map = {c.chunk_id: c for c in vector_store.chunks}

    if method == "keyword":
        # Exact token matching across indexed chunks
        query_tokens = query.split()
        chunk_dicts = [c.to_dict() for c in vector_store.chunks]
        matched = search_chunks_without_lemmatizer(chunk_dicts, query_tokens)
        results = [
            SearchResult(
                chunk=chunk_map.get(c["chunk_id"]),
                source=c.get("source", "Document"),
                score=c.get("score", 1.0),
                metadata=c.get("metadata", {}),
            )
            for c in matched[:top_k]
            if c.get("chunk_id") in chunk_map
        ]
    elif method == "lemmatized":
        # POS-aware root-word matching across indexed chunks
        query_tokens = query.split()
        chunk_dicts = [c.to_dict() for c in vector_store.chunks]
        matched = search_chunks_with_lemmatizer(chunk_dicts, query_tokens)
        results = [
            SearchResult(
                chunk=chunk_map.get(c["chunk_id"]),
                source=c.get("source", "Document"),
                score=c.get("score", 1.0),
                metadata=c.get("metadata", {}),
            )
            for c in matched[:top_k]
            if c.get("chunk_id") in chunk_map
        ]
    else:
        # Default: Modern semantic vector search via all-MiniLM-L6-v2
        results = search_vector_store(
            query=query,
            vector_store=vector_store,
            top_k=top_k
        )

    return render_template(
        "index.html",
        active_page="search",
        indexed_docs=vector_store.list_documents(),
        total_chunks=vector_store.get_chunk_count(),
        results=results,
        query=query,
        method=method,
        top_k=top_k,
        search_executed=True,
        active_mode="doc"
    )


@app.route("/search_legacy", methods=["POST"])
@app.route("/search", methods=["POST"])
def search_legacy():
    """
    Direct sentence-level retrieval across raw input text.
    Maintains 100% backward compatibility with original form inputs and test cases.
    """
    # If the request is from a modern document query calling /search, route to search_documents
    if "query" in request.form and "text" not in request.form:
        return search_documents()

    input_text = request.form.get("text", "")
    raw_keywords = request.form.get("keywords", "")
    keywords = [k.strip() for k in raw_keywords.split(",") if k.strip()]
    choice = request.form.get("choice", "3")

    if not input_text.strip():
        flash("Please provide input text to search.", "warning")
        return redirect(url_for("home"))

    if not keywords:
        flash("Please specify at least one keyword.", "warning")
        return redirect(url_for("home"))

    if choice == "1":
        # Keyword without lemmatizer
        matching_sentences = search_sentences_without_lemmatizer(input_text, keywords)
    elif choice == "2":
        # Lemmatized search
        matching_sentences = search_sentences_with_lemmatizer(input_text, keywords)
    else:
        # Semantic search using modern MiniLM
        semantic_matches = search_sentences_semantic(input_text, keywords)
        matching_sentences = semantic_matches

    return render_template(
        "index.html",
        active_page="search",
        indexed_docs=vector_store.list_documents(),
        total_chunks=vector_store.get_chunk_count(),
        sentences=matching_sentences,
        input_text=input_text,
        input_keywords=raw_keywords,
        choice=choice,
        direct_executed=True,
        active_mode="direct"
    )


@app.route("/load_samples", methods=["POST"])
def load_sample_documents():
    """Index sample test case documents for instant testing."""
    testcases_dir = os.path.join(os.path.dirname(__file__), "TestCases")
    loaded_count = 0

    if os.path.exists(testcases_dir):
        # Sample files to index
        samples = ["TestCase1.txt", "TestCase2.txt", "TestCase3.txt"]
        for sample_file in samples:
            sample_path = os.path.join(testcases_dir, sample_file)
            if os.path.exists(sample_path):
                try:
                    doc = load_document(sample_path, filename=sample_file)
                    index_document_content(doc)
                    loaded_count += 1
                except Exception as e:
                    app.logger.warning(f"Error loading {sample_file}: {e}")

    if loaded_count > 0:
        flash(f"Successfully loaded and indexed {loaded_count} sample documents!", "success")
    else:
        flash("No sample documents found to load.", "warning")

    return redirect(url_for("home"))


@app.route("/clear_index", methods=["POST"])
def clear_index():
    """Clear all documents and embeddings from the in-memory vector store."""
    vector_store.clear()
    flash("In-memory vector store cleared successfully.", "info")
    return redirect(url_for("home"))


@app.route("/roadmap")
def roadmap():
    """Dedicated product roadmap page."""
    return render_template("roadmap.html", active_page="roadmap")


@app.route("/api/health")
def health_check():
    """Deployment health check endpoint."""
    return jsonify({
        "status": "healthy",
        "engine": "Semantic Retrieval Engine",
        "version": "2.0-basic",
        "model": app.config["EMBEDDING_MODEL_NAME"],
        "indexed_documents": vector_store.get_document_count(),
        "total_chunks": vector_store.get_chunk_count()
    })


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=debug_mode)
