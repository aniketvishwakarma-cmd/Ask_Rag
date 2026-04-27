import pytest
from unittest.mock import Mock, patch
from app.services.retrieval_service import RetrievalService
from app.models.document import DocumentChunk


class TestRetrievalService:
    
    def setup_method(self):
        self.retrieval_service = RetrievalService()
    
    def test_singleton_pattern(self):
        """Test that RetrievalService follows singleton pattern"""
        service1 = RetrievalService()
        service2 = RetrievalService()
        assert service1 is service2
    
    def test_build_bm25_index(self):
        """Test BM25 index building"""
        # Create mock chunks
        chunk1 = Mock()
        chunk1.text = "Banking regulation requires capital adequacy"
        chunk1.id = "chunk1"
        
        chunk2 = Mock()
        chunk2.text = "Capital adequacy ratio must be maintained"
        chunk2.id = "chunk2"
        
        chunks = [chunk1, chunk2]
        
        self.retrieval_service.build_bm25_index(chunks)
        
        assert self.retrieval_service.bm25_index is not None
        assert len(self.retrieval_service.chunk_texts) == 2
        assert len(self.retrieval_service.chunk_ids) == 2
        assert "chunk1" in self.retrieval_service.chunk_ids
        assert "chunk2" in self.retrieval_service.chunk_ids
    
    def test_search_bm25(self):
        """Test BM25 search functionality"""
        # Setup index
        chunk1 = Mock()
        chunk1.text = "Banking regulation requires capital adequacy"
        chunk1.id = "chunk1"
        
        chunk2 = Mock()
        chunk2.text = "Capital adequacy ratio must be maintained"
        chunk2.id = "chunk2"
        
        chunks = [chunk1, chunk2]
        self.retrieval_service.build_bm25_index(chunks)
        
        # Test search
        results = self.retrieval_service.search_bm25("capital adequacy", top_k=5)
        
        assert len(results) > 0
        assert all(isinstance(result, tuple) for result in results)
        assert all(len(result) == 2 for result in results)
        assert all(isinstance(result[0], str) for result in results)  # chunk_id
        assert all(isinstance(result[1], (int, float)) for result in results)  # score
    
    def test_search_bm25_no_index(self):
        """Test BM25 search when index is not built"""
        results = self.retrieval_service.search_bm25("test query")
        assert results == []
    
    @patch('app.services.retrieval_service.embedding_service')
    def test_search_vector(self, mock_embedding):
        """Test vector search functionality"""
        # Mock embedding service
        mock_embedding.encode_text.return_value = [0.1, 0.2, 0.3]
        
        # Mock database session
        mock_db = Mock()
        mock_execute = Mock()
        mock_db.execute.return_value = mock_execute
        mock_execute.fetchall.return_value = [
            ("chunk1", 0.85),
            ("chunk2", 0.75)
        ]
        
        results = self.retrieval_service.search_vector(mock_db, "test query", top_k=5)
        
        assert len(results) == 2
        assert results[0] == ("chunk1", 0.85)
        assert results[1] == ("chunk2", 0.75)
        
        # Verify embedding was called
        mock_embedding.encode_text.assert_called_once_with("test query")
    
    def test_reciprocal_rank_fusion(self):
        """Test reciprocal rank fusion"""
        bm25_results = [("chunk1", 0.9), ("chunk2", 0.8), ("chunk3", 0.7)]
        vector_results = [("chunk2", 0.85), ("chunk1", 0.75), ("chunk4", 0.65)]
        
        fused_results = self.retrieval_service.reciprocal_rank_fusion(bm25_results, vector_results)
        
        assert len(fused_results) > 0
        # chunk1 and chunk2 should appear in both lists and get higher scores
        fused_dict = dict(fused_results)
        assert "chunk1" in fused_dict
        assert "chunk2" in fused_dict
        assert "chunk3" in fused_dict
        assert "chunk4" in fused_dict
    
    @patch('app.services.retrieval_service.settings')
    def test_rerank_with_cohere_no_key(self, mock_settings):
        """Test reranking when Cohere API key is not provided"""
        mock_settings.cohere_api_key = None
        
        documents = ["doc1", "doc2", "doc3"]
        query = "test query"
        
        result = self.retrieval_service.rerank_with_cohere(documents, query, top_k=2)
        
        # Should return original order when no API key
        assert result == [0, 1, 2]
    
    @patch('app.services.retrieval_service.settings')
    @patch('app.services.retrieval_service.co')
    def test_rerank_with_cohere_success(self, mock_cohere, mock_settings):
        """Test successful reranking with Cohere"""
        mock_settings.cohere_api_key = "test-key"
        
        # Mock Cohere response
        mock_client = Mock()
        mock_cohere.Client.return_value = mock_client
        mock_rerank = Mock()
        mock_client.rerank.return_value = mock_rerank
        
        # Mock rerank results
        mock_result1 = Mock()
        mock_result1.index = 2  # Original index 2 now ranked 1st
        mock_result2 = Mock()
        mock_result2.index = 0  # Original index 0 now ranked 2nd
        
        mock_rerank.results = [mock_result1, mock_result2]
        
        documents = ["doc1", "doc2", "doc3"]
        query = "test query"
        
        result = self.retrieval_service.rerank_with_cohere(documents, query, top_k=2)
        
        assert result == [2, 0]
        mock_cohere.Client.assert_called_once_with("test-key")
        mock_client.rerank.assert_called_once()
    
    @patch('app.services.retrieval_service.embedding_service')
    def test_search_integration(self, mock_embedding):
        """Test the main search method integration"""
        # Mock embedding service
        mock_embedding.encode_text.return_value = [0.1, 0.2, 0.3]
        
        # Mock database session and chunks
        mock_db = Mock()
        mock_execute = Mock()
        mock_db.execute.return_value = mock_execute
        mock_execute.fetchall.return_value = [("chunk1", 0.85)]
        
        mock_chunk = Mock()
        mock_chunk.id = "chunk1"
        mock_chunk.text = "Test chunk content"
        mock_chunk.metadata = {"page_number": 1}
        
        mock_db.query.return_value.filter.return_value.all.return_value = [mock_chunk]
        
        # Setup BM25 index
        chunk1 = Mock()
        chunk1.text = "Test chunk content"
        chunk1.id = "chunk1"
        self.retrieval_service.build_bm25_index([chunk1])
        
        results = self.retrieval_service.search(mock_db, "test query", top_k=5)
        
        assert len(results) > 0
        assert 'chunk_id' in results[0]
        assert 'text' in results[0]
        assert 'metadata' in results[0]
        assert 'score' in results[0]
        assert 'rank' in results[0]
