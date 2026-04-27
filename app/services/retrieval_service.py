import numpy as np
import uuid
from typing import List, Dict, Tuple, Optional
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util
import redis
import json
import logging
from sqlalchemy import text
from sqlalchemy.orm import Session
from ..models.document import Document, DocumentChunk
from ..core.config import settings
from ..core.database import get_redis
from .embedding_service import embedding_service

logger = logging.getLogger(__name__)

try:
    import cohere as co
except ImportError:
    co = None


class RetrievalService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.bm25_index = None
        self.chunk_texts = []
        self.chunk_ids = []
        self.redis_client = get_redis()
        self._initialized = True
        logger.info("RetrievalService initialized")
    
    def build_bm25_index(self, chunks: List[DocumentChunk]):
        """Build BM25 index from document chunks"""
        try:
            if not chunks:
                logger.warning("No chunks provided to build BM25 index")
                self.bm25_index = None
                self.chunk_texts = []
                self.chunk_ids = []
                return
            
            self.chunk_texts = [chunk.text for chunk in chunks]
            self.chunk_ids = [str(chunk.id) for chunk in chunks]
            
            # Tokenize texts for BM25
            tokenized_texts = [text.lower().split() for text in self.chunk_texts]
            self.bm25_index = BM25Okapi(tokenized_texts)
            
            logger.info(f"Built BM25 index with {len(chunks)} chunks")
        except Exception as e:
            logger.error(f"Error building BM25 index: {str(e)}")
            raise
    
    def search_bm25(self, query: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search using BM25"""
        if not self.bm25_index:
            logger.warning("BM25 index not built")
            return []
        
        try:
            tokenized_query = query.lower().split()
            scores = self.bm25_index.get_scores(tokenized_query)
            
            # Get top-k results
            top_indices = np.argsort(scores)[::-1][:top_k]
            results = [(self.chunk_ids[i], float(scores[i])) for i in top_indices if scores[i] != 0]
            
            return results
        except Exception as e:
            logger.error(f"Error in BM25 search: {str(e)}")
            return []
    
    def search_vector(self, db: Session, query: str, source_filters: Optional[List[str]] = None, top_k: int = 10) -> List[Tuple[str, float]]:
        """Search using vector similarity with pgvector"""
        try:
            # Get query embedding
            query_embedding = embedding_service.encode_text(query)

            dialect_name = db.bind.dialect.name if db.bind is not None else ""
            if dialect_name == "sqlite":
                return self._search_vector_sqlite(db, query_embedding, source_filters, top_k)
            
            # Build SQL query for vector search
            query_sql = """
            SELECT id, 1 - (embedding <=> :embedding) as similarity
            FROM document_chunks
            WHERE embedding IS NOT NULL
            """
            params = {"embedding": query_embedding, "top_k": top_k}
            
            # Add source filters if provided
            if source_filters:
                query_sql += """
                AND document_id IN (
                    SELECT id FROM documents WHERE source_type = ANY(:source_filters)
                )
                """
                params["source_filters"] = source_filters
            
            query_sql += " ORDER BY similarity DESC LIMIT :top_k"
            
            # Execute query
            result = db.execute(text(query_sql), params)
            results = [(str(row[0]), float(row[1])) for row in result.fetchall()]
            
            return results
        except Exception as e:
            logger.error(f"Error in vector search: {str(e)}")
            return []

    def _search_vector_sqlite(
        self,
        db: Session,
        query_embedding: List[float],
        source_filters: Optional[List[str]] = None,
        top_k: int = 10
    ) -> List[Tuple[str, float]]:
        """Search JSON-stored embeddings in SQLite using cosine similarity."""
        chunk_query = db.query(DocumentChunk).filter(DocumentChunk.embedding.isnot(None))
        if source_filters:
            chunk_query = chunk_query.join(Document).filter(Document.source_type.in_(source_filters))

        query_vector = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return []

        results = []
        skipped_dimension_mismatch = 0
        for chunk in chunk_query.all():
            if not chunk.embedding:
                continue

            chunk_vector = np.array(chunk.embedding, dtype=np.float32)
            if chunk_vector.shape != query_vector.shape:
                skipped_dimension_mismatch += 1
                continue

            chunk_norm = np.linalg.norm(chunk_vector)
            if chunk_norm == 0:
                continue

            similarity = float(np.dot(query_vector, chunk_vector) / (query_norm * chunk_norm))
            results.append((str(chunk.id), similarity))

        if skipped_dimension_mismatch:
            logger.warning(
                "Skipped %s chunks due to embedding dimension mismatch with query vector shape %s",
                skipped_dimension_mismatch,
                query_vector.shape
            )

        return sorted(results, key=lambda item: item[1], reverse=True)[:top_k]
    
    def reciprocal_rank_fusion(self, bm25_results: List[Tuple[str, float]], 
                             vector_results: List[Tuple[str, float]], 
                             k: int = 60) -> List[Tuple[str, float]]:
        """Combine BM25 and vector results using Reciprocal Rank Fusion"""
        try:
            # Create score dictionaries
            scores = {}
            
            # Add BM25 scores (normalized)
            for i, (doc_id, score) in enumerate(bm25_results):
                scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + i + 1)
            
            # Add vector scores (normalized)
            for i, (doc_id, score) in enumerate(vector_results):
                scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + i + 1)
            
            # Sort by final score
            sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            return sorted_results
        except Exception as e:
            logger.error(f"Error in reciprocal rank fusion: {str(e)}")
            return []
    
    def rerank_with_cohere(self, documents: List[str], query: str, top_k: int = 5) -> List[int]:
        """Rerank documents using Cohere (optional)"""
        if not settings.cohere_api_key:
            logger.info("Cohere API key not provided, skipping reranking")
            return list(range(len(documents)))

        if co is None:
            logger.warning("Cohere package is not available, skipping reranking")
            return list(range(len(documents)))
        
        try:
            client = co.Client(settings.cohere_api_key)
            
            results = client.rerank(
                model="rerank-v3.5",
                query=query,
                documents=documents,
                top_n=top_k,
                return_documents=True
            )
            
            # Return indices of reranked documents
            reranked_indices = []
            for result in results.results:
                reranked_indices.append(result.index)
            
            return reranked_indices
        except Exception as e:
            logger.error(f"Error in Cohere reranking: {str(e)}")
            return list(range(len(documents)))
    
    def search(self, db: Session, query: str, source_filters: Optional[List[str]] = None, 
               top_k: int = 5, use_reranking: bool = True) -> List[Dict]:
        """Main search method combining all retrieval techniques"""
        try:
            # BM25 search
            bm25_results = self.search_bm25(query, top_k=settings.top_k_bm25)
            
            # Vector search
            vector_results = self.search_vector(db, query, source_filters, top_k=settings.top_k_vector)
            
            # Combine results
            fused_results = self.reciprocal_rank_fusion(bm25_results, vector_results)
            
            # Get top candidates for reranking
            top_candidates = fused_results[:settings.top_k_final * 2] if use_reranking else fused_results[:top_k]
            
            # Get full chunk data
            candidate_ids = [doc_id for doc_id, _ in top_candidates]
            query_candidate_ids = self._coerce_chunk_ids(candidate_ids)
            chunks = db.query(DocumentChunk).filter(DocumentChunk.id.in_(query_candidate_ids)).all()
            
            # Create document list for reranking
            id_to_chunk = {}
            for chunk in chunks:
                id_to_chunk[str(chunk.id)] = chunk

            ordered_chunks = [id_to_chunk[chunk_id] for chunk_id in candidate_ids if chunk_id in id_to_chunk]
            documents = [chunk.text for chunk in ordered_chunks]
            
            # Rerank if enabled
            if use_reranking and len(documents) > 1:
                reranked_indices = self.rerank_with_cohere(documents, query, top_k)
                final_chunks = [ordered_chunks[i] for i in reranked_indices[:top_k] if i < len(ordered_chunks)]
            else:
                # Sort by fused score
                chunk_scores = dict(top_candidates)
                final_chunks = sorted(ordered_chunks, key=lambda x: chunk_scores.get(str(x.id), 0), reverse=True)[:top_k]
            
            # Format results
            results = []
            for i, chunk in enumerate(final_chunks):
                results.append({
                    'chunk_id': str(chunk.id),
                    'text': chunk.text,
                    'metadata': {
                        'chapter': chunk.chapter,
                        'section': chunk.section,
                        'clause_ref': chunk.clause_ref,
                        'page_number': chunk.page_number,
                        'document_id': str(chunk.document_id)
                    },
                    'score': fused_results[i][1] if i < len(fused_results) else 0.0,
                    'rank': i + 1
                })
            
            return results
        except Exception as e:
            logger.error(f"Error in search: {str(e)}")
            return []

    def _coerce_chunk_ids(self, chunk_ids: List[str]) -> List:
        """Convert UUID-looking strings for SQLAlchemy UUID columns."""
        normalized_ids = []
        for chunk_id in chunk_ids:
            try:
                normalized_ids.append(uuid.UUID(str(chunk_id)))
            except ValueError:
                normalized_ids.append(chunk_id)
        return normalized_ids
    
    def get_chunk_by_id(self, db: Session, chunk_id: str) -> Optional[DocumentChunk]:
        """Get chunk by ID"""
        try:
            return db.query(DocumentChunk).filter(DocumentChunk.id == chunk_id).first()
        except Exception as e:
            logger.error(f"Error getting chunk {chunk_id}: {str(e)}")
            return None
    
    def refresh_index(self, db: Session):
        """Refresh BM25 index with latest chunks"""
        try:
            chunks = db.query(DocumentChunk).all()
            self.build_bm25_index(chunks)
            logger.info("BM25 index refreshed")
        except Exception as e:
            logger.error(f"Error refreshing index: {str(e)}")


# Singleton instance
retrieval_service = RetrievalService()
