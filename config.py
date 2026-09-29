import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    """Application configuration."""
    SECRET_KEY = os.environ.get("SECRET_KEY", "ssre-default-dev-secret-key-2026")
    UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER", os.path.join(BASE_DIR, "uploads"))
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload limit
    ALLOWED_EXTENSIONS = {"txt", "pdf"}
    
    # Retrieval defaults
    CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "50"))
    DEFAULT_TOP_K = int(os.environ.get("DEFAULT_TOP_K", "5"))
    EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
