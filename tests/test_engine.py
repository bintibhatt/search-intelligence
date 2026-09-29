import io
import os
import unittest
import numpy as np

from app import app, vector_store, index_document_content
from config import Config
from nlp.preprocessing import normalize_text, split_sentences, lemmatize_keywords, lemmatize_text
from nlp.embeddings import EmbeddingEngine, compute_cosine_similarity
from ingestion.loader import load_document, load_text, load_pdf, UnsupportedFormatError, IngestionError
from retrieval.chunker import chunk_text, chunk_document
from retrieval.vector_store import InMemoryVectorStore
from search.keyword import search_sentences_without_lemmatizer, search_chunks_without_lemmatizer
from search.lemmatized import search_sentences_with_lemmatizer, search_chunks_with_lemmatizer
from search.semantic import search_sentences_semantic, search_vector_store


class TestV2RetrievalEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()
        cls.engine = EmbeddingEngine()

    def setUp(self):
        vector_store.clear()

    # 1. Keyword search (sentence & chunk level)
    def test_keyword_search(self):
        text = "Time is a valuable resource. Running on a tight schedule requires careful planning."
        # Match "tight"
        res = search_sentences_without_lemmatizer(text, ["tight"])
        self.assertEqual(len(res), 1)
        self.assertIn("tight schedule", res[0])

        # Chunk-level keyword search
        chunks = chunk_text(text, chunk_size=200, overlap=20, source="test.txt")
        chunk_dicts = [c.to_dict() for c in chunks]
        chunk_res = search_chunks_without_lemmatizer(chunk_dicts, ["planning"])
        self.assertGreaterEqual(len(chunk_res), 1)

    # 2. Lemmatized search (root-word matching)
    def test_lemmatized_search(self):
        text = "The difficulties we face while managing our time can make us feel like sprinting."
        # "difficulty" should match "difficulties" via POS-aware lemmatization
        res = search_sentences_with_lemmatizer(text, ["difficulty"])
        self.assertEqual(len(res), 1)
        self.assertIn("difficulties", res[0])

        # "sprint" should match "sprinting"
        res_sprint = search_sentences_with_lemmatizer(text, ["sprint"])
        self.assertEqual(len(res_sprint), 1)

        # Chunk-level lemmatized search
        chunks = chunk_text(text, chunk_size=200, overlap=20, source="test.txt")
        chunk_dicts = [c.to_dict() for c in chunks]
        chunk_res = search_chunks_with_lemmatizer(chunk_dicts, ["difficulty"])
        self.assertEqual(len(chunk_res), 1)
        self.assertGreater(chunk_res[0]["score"], 0)

    # 3. Modern semantic search
    def test_semantic_search(self):
        text = (
            "Time is a valuable resource that slips through our fingers. "
            "Artificial intelligence models process high-dimensional vector representations. "
            "Proper sleep and hydration improve physical endurance."
        )
        res = search_sentences_semantic(text, "machine learning algorithms embeddings", threshold=0.3)
        self.assertGreaterEqual(len(res), 1)
        self.assertIn("Artificial intelligence", res[0]["sentence"])
        self.assertGreater(res[0]["score"], 0.3)

    # 4. TXT ingestion
    def test_txt_ingestion(self):
        sample_txt = "Information Retrieval systems index documents and compute similarity scores."
        stream = io.BytesIO(sample_txt.encode("utf-8"))
        doc = load_document(stream, filename="test_doc.txt")
        self.assertEqual(doc.source, "test_doc.txt")
        self.assertEqual(doc.metadata["format"], "txt")
        self.assertIn("Information Retrieval", doc.content)

    # 5. PDF ingestion
    def test_pdf_ingestion(self):
        pdf_path = os.path.join(os.path.dirname(__file__), "..", "TestCases", "sample_puppy_health.pdf")
        if os.path.exists(pdf_path):
            doc = load_document(pdf_path, filename="sample_puppy_health.pdf")
            self.assertEqual(doc.source, "sample_puppy_health.pdf")
            self.assertEqual(doc.metadata["format"], "pdf")
            self.assertIn("canine digestive health", doc.content)

    # 6. Chunking
    def test_chunking(self):
        long_text = "Sentence one is here. " * 30  # ~660 chars
        chunks = chunk_text(long_text, chunk_size=200, overlap=30, document_id="doc_1", source="long.txt")
        self.assertGreater(len(chunks), 1)
        for i, c in enumerate(chunks):
            self.assertEqual(c.document_id, "doc_1")
            self.assertEqual(c.chunk_index, i)
            self.assertIn("start_char", c.metadata)
            self.assertIn("end_char", c.metadata)
            self.assertLessEqual(len(c.text), 230)

        # Invalid chunk arguments should raise ValueError
        with self.assertRaises(ValueError):
            chunk_text("test", chunk_size=50, overlap=50)

    # 7. Empty query
    def test_empty_query(self):
        response = self.client.post("/search_documents", data={"query": "", "method": "semantic"}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Please enter a query to search", response.data)

    # 8. Empty document
    def test_empty_document(self):
        stream = io.BytesIO(b"   \n   ")
        response = self.client.post(
            "/upload",
            data={"file": (stream, "empty.txt")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"empty or contains no extractable text", response.data)

    # 9. Invalid file type
    def test_invalid_file_type(self):
        stream = io.BytesIO(b"binary data")
        response = self.client.post(
            "/upload",
            data={"file": (stream, "malicious.exe")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Unsupported file format", response.data)

    # 10. Top-K retrieval
    def test_top_k_retrieval(self):
        sample_doc = load_text(
            io.BytesIO(
                (
                    "Python is a popular programming language for data science. "
                    "JavaScript is widely used for front-end web development. "
                    "Rust provides memory safety guarantees without a garbage collector. "
                    "Golang excels at scalable concurrent network microservices. "
                    "C++ delivers ultra-high performance graphics and systems computing."
                ).encode("utf-8")
            ),
            filename="languages.txt"
        )
        index_document_content(sample_doc)

        response = self.client.post(
            "/search_documents",
            data={"query": "programming languages and web software", "method": "semantic", "top_k": 3},
            follow_redirects=True
        )
        self.assertEqual(response.status_code, 200)
        # Should render 3 result cards
        self.assertIn(b"Retrieved Results", response.data)
        self.assertIn(b"languages.txt", response.data)

    # 11. Source metadata preservation
    def test_source_metadata(self):
        doc = load_text(io.BytesIO(b"Doc content with rich metadata."), filename="source_meta_doc.txt")
        chunks = chunk_document(doc, chunk_size=200, overlap=20)
        self.assertEqual(chunks[0].source, "source_meta_doc.txt")
        self.assertEqual(chunks[0].metadata["format"], "txt")

    # 12. Application startup & health check
    def test_application_startup_and_health(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Semantic Retrieval Engine", res.data)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        data = health.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["model"], "all-MiniLM-L6-v2")

    # 13. Upload error handling
    def test_upload_error_handling(self):
        # Post without file part
        res = self.client.post("/upload", data={}, follow_redirects=True)
        self.assertIn(b"No file part in the upload request", res.data)

        # Post with empty filename
        stream = io.BytesIO(b"")
        res2 = self.client.post("/upload", data={"file": (stream, "")}, follow_redirects=True)
        self.assertIn(b"No file selected for upload", res2.data)

    # 14. No-results state
    def test_no_results_state(self):
        doc = load_text(io.BytesIO(b"Astronomy studies stars, galaxies, and planetary orbits."), filename="space.txt")
        index_document_content(doc)

        # Exact keyword search for non-existent token
        response = self.client.post(
            "/search_documents",
            data={"query": "xylophone_nonexistent_term_404", "method": "keyword", "top_k": 5},
            follow_redirects=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"No matching document chunks found", response.data)

    # 15. Roadmap page
    def test_roadmap_page(self):
        res = self.client.get("/roadmap")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Product Roadmap", res.data)
        self.assertIn(b"V2 Basic", res.data)
        self.assertIn(b"V2.1", res.data)
        self.assertIn(b"V2.2", res.data)
        self.assertIn(b"BM25", res.data)

    # 16. Legacy direct sentence retrieval
    def test_legacy_direct_retrieval(self):
        raw_text = "Time is a valuable resource. Managing time can be challenging."
        # Basic keyword mode
        res1 = self.client.post(
            "/search_legacy",
            data={"text": raw_text, "keywords": "time", "choice": "1"},
            follow_redirects=True
        )
        self.assertEqual(res1.status_code, 200)
        self.assertIn(b"Sentence Retrieval Results", res1.data)

        # Lemmatized mode
        res2 = self.client.post(
            "/search_legacy",
            data={"text": raw_text, "keywords": "manage", "choice": "2"},
            follow_redirects=True
        )
        self.assertEqual(res2.status_code, 200)
        self.assertIn(b"Managing time can be challenging", res2.data)

        # Semantic mode
        res3 = self.client.post(
            "/search_legacy",
            data={"text": raw_text, "keywords": "productivity schedule", "choice": "3"},
            follow_redirects=True
        )
        self.assertEqual(res3.status_code, 200)
        self.assertIn(b"Sentence Retrieval Results", res3.data)


if __name__ == "__main__":
    unittest.main()
