import os
import gradio as gr
from config import Config
from nlp.embeddings import EmbeddingEngine
from ingestion.loader import load_document, UnsupportedFormatError, IngestionError
from retrieval.chunker import chunk_document
from retrieval.vector_store import InMemoryVectorStore, SearchResult
from search.keyword import search_sentences_without_lemmatizer, search_chunks_without_lemmatizer
from search.lemmatized import search_sentences_with_lemmatizer, search_chunks_with_lemmatizer
from search.semantic import search_sentences_semantic, search_vector_store

# Initialize engine and vector store singletons
embedding_engine = EmbeddingEngine(model_name=Config.EMBEDDING_MODEL_NAME)
vector_store = InMemoryVectorStore()


def preload_default_sample():
    """Preload sample document on startup."""
    sample_path = os.path.join(os.path.dirname(__file__), "TestCases", "TestCase1.txt")
    if os.path.exists(sample_path) and vector_store.get_document_count() == 0:
        try:
            doc = load_document(sample_path, filename="TestCase1-TimeManagement.txt")
            chunks = chunk_document(doc, chunk_size=Config.CHUNK_SIZE, overlap=Config.CHUNK_OVERLAP)
            if chunks:
                embeddings = embedding_engine.encode([c.text for c in chunks])
                vector_store.add(chunks, embeddings)
        except Exception:
            pass


preload_default_sample()


def get_status_text():
    docs = vector_store.list_documents()
    total_chunks = vector_store.get_chunk_count()
    if not docs:
        return "📁 **Indexed Documents:** 0 | **Total Chunks:** 0\n\n*(No documents indexed yet)*"
    doc_lines = [f"- **{d['source']}** ({d['chunk_count']} chunks)" for d in docs]
    return f"📁 **Indexed Documents:** {len(docs)} | **Total Chunks:** {total_chunks}\n\n" + "\n".join(doc_lines)


def handle_upload(file):
    if file is None:
        return get_status_text(), "⚠️ Please choose a file to upload."
    file_path = file.name
    filename = os.path.basename(file_path)

    try:
        doc = load_document(file_path, filename=filename)
        if not doc.content.strip():
            return get_status_text(), f"⚠️ File '{filename}' is empty."

        chunks = chunk_document(doc, chunk_size=Config.CHUNK_SIZE, overlap=Config.CHUNK_OVERLAP)
        if not chunks:
            return get_status_text(), f"⚠️ No chunks generated from '{filename}'."

        embeddings = embedding_engine.encode([c.text for c in chunks])
        vector_store.add(chunks, embeddings)
        return get_status_text(), f"✅ Successfully indexed '{filename}' ({len(chunks)} chunks)."
    except Exception as e:
        return get_status_text(), f"❌ Ingestion Error: {str(e)}"


def handle_load_samples():
    testcases_dir = os.path.join(os.path.dirname(__file__), "TestCases")
    loaded = 0
    samples = ["TestCase1.txt", "TestCase2.txt", "sample_puppy_health.pdf"]
    for s in samples:
        path = os.path.join(testcases_dir, s)
        if os.path.exists(path):
            try:
                doc = load_document(path, filename=s)
                chunks = chunk_document(doc, chunk_size=Config.CHUNK_SIZE, overlap=Config.CHUNK_OVERLAP)
                if chunks:
                    embeddings = embedding_engine.encode([c.text for c in chunks])
                    vector_store.add(chunks, embeddings)
                    loaded += 1
            except Exception:
                pass
    return get_status_text(), f"✅ Loaded and indexed {loaded} sample documents."


def handle_clear():
    vector_store.clear()
    return get_status_text(), "ℹ️ Document collection cleared."


def handle_search(query, method, top_k):
    if not query or not query.strip():
        return "⚠️ *Please enter a search query.*"
    if vector_store.get_chunk_count() == 0:
        return "⚠️ *No documents are indexed. Please upload a file or load samples first.*"

    query = query.strip()
    top_k = int(top_k)
    results = []
    chunk_map = {c.chunk_id: c for c in vector_store.chunks}

    if "Keyword" in method:
        query_tokens = query.split()
        chunk_dicts = [c.to_dict() for c in vector_store.chunks]
        matched = search_chunks_without_lemmatizer(chunk_dicts, query_tokens)
        results = [
            SearchResult(
                chunk=chunk_map.get(c["chunk_id"]),
                source=c.get("source", "Document"),
                score=c.get("score", 1.0),
                metadata=c.get("metadata", {})
            )
            for c in matched[:top_k] if c.get("chunk_id") in chunk_map
        ]
    elif "Lemmatized" in method:
        query_tokens = query.split()
        chunk_dicts = [c.to_dict() for c in vector_store.chunks]
        matched = search_chunks_with_lemmatizer(chunk_dicts, query_tokens)
        results = [
            SearchResult(
                chunk=chunk_map.get(c["chunk_id"]),
                source=c.get("source", "Document"),
                score=c.get("score", 1.0),
                metadata=c.get("metadata", {})
            )
            for c in matched[:top_k] if c.get("chunk_id") in chunk_map
        ]
    else:
        results = search_vector_store(query=query, vector_store=vector_store, top_k=top_k)

    if not results:
        return f"🔍 **No matching results found** for query: *'{query}'* via {method}."

    md_output = [f"### 🎯 Retrieved {len(results)} Result{'s' if len(results) != 1 else ''} for *'{query}'*\n"]
    for i, r in enumerate(results, 1):
        md_output.append(
            f"**#{i} &bull; {r.source}** (Chunk {r.chunk.chunk_index}) &nbsp;&bull;&nbsp; **Score:** `{r.score:.4f}`\n\n"
            f"> {r.chunk.text}\n\n"
            f"<details><summary><small>Metadata</small></summary>\n\n"
            f"- Document ID: `{r.chunk.document_id}`\n"
            f"- Characters: `{r.chunk.metadata.get('start_char', 0)} - {r.chunk.metadata.get('end_char', 0)}`\n"
            f"</details>\n\n---"
        )
    return "\n\n".join(md_output)


def handle_sentence_search(text, keywords_str, choice):
    if not text.strip() or not keywords_str.strip():
        return "⚠️ *Please provide both paragraph text and keywords.*"
    keywords = [k.strip() for k in keywords_str.split(",") if k.strip()]
    if not keywords:
        return "⚠️ *Please provide at least one keyword.*"

    if choice == "Exact Keyword Search":
        matches = search_sentences_without_lemmatizer(text, keywords)
        if not matches:
            return "No matching sentences found."
        return "\n\n".join([f"- {s}" for s in matches])
    elif choice == "Lemmatized Root Word Search":
        matches = search_sentences_with_lemmatizer(text, keywords)
        if not matches:
            return "No matching sentences found."
        return "\n\n".join([f"- {s}" for s in matches])
    else:
        matches = search_sentences_semantic(text, keywords)
        if not matches:
            return "No matching sentences found."
        return "\n\n".join([f"- **(Score: {m['score']:.4f})** {m['sentence']}" for m in matches])


# Build modern Gradio interface
with gr.Blocks(title="Semantic Retrieval Engine") as demo:
    gr.Markdown("# 🔍 Semantic Retrieval Engine (V2 Basic)")
    gr.Markdown(
        "Search across documents using **modern transformer embeddings (`all-MiniLM-L6-v2`)**, "
        "exact keyword matching, and root-word lemmatization."
    )

    with gr.Tabs():
        with gr.TabItem("📄 Document Collection Search"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 1. Document Collection")
                    file_input = gr.File(label="Upload TXT or PDF", file_types=[".txt", ".pdf"])
                    upload_btn = gr.Button("Ingest & Index Document", variant="primary")
                    with gr.Row():
                        sample_btn = gr.Button("Load Sample Docs")
                        clear_btn = gr.Button("Clear Index", variant="stop")
                    doc_status = gr.Markdown(value=get_status_text())
                    action_msg = gr.Markdown(value="")

                with gr.Column(scale=2):
                    gr.Markdown("### 2. Search & Retrieval")
                    query_input = gr.Textbox(
                        label="Search Query",
                        placeholder="Enter concept or query (e.g. 'canine digestive health and probiotics')",
                        lines=1
                    )
                    with gr.Row():
                        method_radio = gr.Radio(
                            choices=[
                                "Semantic Search (all-MiniLM-L6-v2)",
                                "Exact Keyword Search",
                                "Lemmatized Root Word Search"
                            ],
                            value="Semantic Search (all-MiniLM-L6-v2)",
                            label="Retrieval Paradigm"
                        )
                        top_k_slider = gr.Slider(minimum=1, maximum=10, value=3, step=1, label="Top-K Results")
                    search_btn = gr.Button("Search Documents", variant="primary")
                    results_output = gr.Markdown(value="*Results will appear here after searching.*")

            upload_btn.click(handle_upload, inputs=[file_input], outputs=[doc_status, action_msg])
            sample_btn.click(handle_load_samples, inputs=[], outputs=[doc_status, action_msg])
            clear_btn.click(handle_clear, inputs=[], outputs=[doc_status, action_msg])
            search_btn.click(handle_search, inputs=[query_input, method_radio, top_k_slider], outputs=[results_output])

        with gr.TabItem("📝 Direct Sentence Mode (Test Cases)"):
            gr.Markdown("### Sentence-Level Retrieval (Preserves Original Test Case Workflow)")
            text_input = gr.Textbox(
                label="Input Paragraph",
                placeholder="Paste paragraph text here...",
                lines=5,
                value="Time is a valuable resource that we often find slipping through our fingers. Managing time effectively can be a daunting task, particularly when we encounter difficulties that disrupt our plans. Running on a tight schedule requires careful planning and discipline."
            )
            keywords_input = gr.Textbox(
                label="Target Keywords (comma-separated)",
                placeholder="e.g. time, difficult, schedule",
                value="time, difficult"
            )
            choice_radio = gr.Radio(
                choices=["Exact Keyword Search", "Lemmatized Root Word Search", "Semantic Context Search"],
                value="Semantic Context Search",
                label="Search Technique"
            )
            sent_search_btn = gr.Button("Run Sentence Retrieval", variant="primary")
            sent_results_output = gr.Markdown()
            sent_search_btn.click(
                handle_sentence_search,
                inputs=[text_input, keywords_input, choice_radio],
                outputs=[sent_results_output]
            )

        with gr.TabItem("🗺️ Product Roadmap"):
            gr.Markdown("""
### 🚀 Product Roadmap
#### ✅ Current: V2 Basic (Live)
- **Modern Transformer Embeddings:** Upgraded to `all-MiniLM-L6-v2` loaded once via Singleton.
- **Document Ingestion:** Full extraction and normalization for `.txt` and `.pdf` documents.
- **Sliding-Window Chunking:** Configurable chunk size and overlap preserving word boundaries.
- **Transparent In-Memory Vector Store:** Exact cosine similarity Top-K ranking without heavy databases.
- **Preserved Lexical Retrieval:** Exact keyword matching and POS-aware lemmatized search.

#### ⏳ Next: V2.1 (Planned)
- **BM25 Lexical Retrieval:** Probabilistic relevance scoring for technical terms and acronyms.
- **Hybrid Retrieval (RRF):** Reciprocal Rank Fusion merging lexical and semantic rank lists.
- **IR Evaluation Framework:** Automated benchmarks for Precision@K, Recall@K, and MRR.

#### 🔮 Future: V2.2 (Planned RAG)
- **Context Construction:** Dynamic token-budget assembly of highest-ranked chunks.
- **LLM Grounding:** Generation with frontier language models strictly cited from sources.
""")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
