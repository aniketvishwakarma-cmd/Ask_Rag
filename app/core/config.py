from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql://postgres:postgres@localhost:5432/regintel"
    redis_url: str = "redis://localhost:6379"
    
    # Security
    secret_key: str = "your-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    # LLM APIs
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    cohere_api_key: Optional[str] = None
    
    # Embedding Model
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    hf_token: Optional[str] = None
    
    # Document Processing
    max_chunk_size: int = 1000
    chunk_overlap: int = 200
    max_file_size_mb: int = 50
    
    # RAG Configuration
    top_k_bm25: int = 10
    top_k_vector: int = 10
    top_k_final: int = 5
    confidence_threshold: float = 0.7
    
    # Crawler Settings
    crawler_enabled: bool = False
    crawler_interval_hours: int = 24
    rbi_base_url: str = "https://www.rbi.org.in"
    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"


settings = Settings()
