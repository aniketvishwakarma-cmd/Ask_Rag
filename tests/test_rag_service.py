import pytest
from unittest.mock import Mock, patch
from app.services.rag_service import RAGService
from app.models.document import DocumentChunk, QueryLog, AuditLog


class TestRAGService:
    
    def setup_method(self):
        self.rag_service = RAGService()
    
    def test_generate_strict_grounded_prompt(self):
        """Test prompt generation"""
        query = "What are the capital adequacy requirements?"
        chunks = [
            {
                'text': 'Banks must maintain a minimum capital adequacy ratio of 10%',
                'metadata': {'document_id': 'doc1', 'chapter': 'Chapter 1', 'page_number': 1}
            }
        ]
        
        prompt = self.rag_service.generate_strict_grounded_prompt(query, chunks)
        
        assert query in prompt
        assert 'STRICT RULES' in prompt
        assert 'no citation = no answer' in prompt.lower()
        assert chunks[0]['text'] in prompt
    
    def test_extract_citations_from_response(self):
        """Test citation extraction"""
        response = "According to [DOC 1], banks must maintain CAR. [DOC 2] provides additional details."
        citations = self.rag_service.extract_citations_from_response(response)
        
        assert '1' in citations
        assert '2' in citations
        assert len(citations) == 2
    
    def test_extract_claims_for_verification(self):
        """Test claim extraction for verification"""
        response = "The penalty is ₹10,000 and must be paid within 30 days by 31-12-2024 at 5% interest."
        claims = self.rag_service._extract_claims_for_verification(response)
        
        assert any('₹10,000' in claim for claim in claims)
        assert any('30 days' in claim for claim in claims)
        assert any('31-12-2024' in claim for claim in claims)
        assert any('5%' in claim for claim in claims)
    
    def test_calculate_confidence_score(self):
        """Test confidence score calculation"""
        response = "Test response"
        chunks = [{'score': 0.8}, {'score': 0.7}]
        verification = {
            'valid_citations': ['DOC 1', 'DOC 2'],
            'invalid_citations': [],
            'hallucination_flags': []
        }
        
        confidence = self.rag_service.calculate_confidence_score(response, chunks, verification)
        
        assert 0 <= confidence <= 1
        assert confidence > 0.5  # Should be high with good citations and scores
    
    def test_parse_structured_response(self):
        """Test structured response parsing"""
        response = """ANSWER: Banks must maintain 10% CAR.
SIMPLE_EXPLANATION: Banks need to keep capital as buffer.
KEY_FACTS: 
- Minimum 10% CAR required
- Applies to all scheduled banks
CITATIONS: [DOC 1]
CONFIDENCE: HIGH"""
        
        parsed = self.rag_service._parse_structured_response(response)
        
        assert 'Banks must maintain 10% CAR' in parsed['answer']
        assert 'buffer' in parsed['simple_explanation']
        assert len(parsed['key_facts']) > 0
        assert 'DOC 1' in parsed['citations']
    
    def test_insufficient_evidence_response(self):
        """Test handling of insufficient evidence response"""
        response = "INSUFFICIENT EVIDENCE: The provided documents do not contain enough information."
        parsed = self.rag_service._parse_structured_response(response)
        
        assert 'INSUFFICIENT EVIDENCE' in parsed['answer']
        assert 'not contain enough information' in parsed['simple_explanation']
        assert len(parsed['citations']) == 0

    def test_plain_error_response_is_visible(self):
        """Test that unstructured provider errors do not render as a blank answer."""
        response = "ERROR: Failed to generate response from the AI provider."
        parsed = self.rag_service._parse_structured_response(response)

        assert response in parsed['answer']
        assert parsed['simple_explanation']
    
    @patch('app.services.rag_service.retrieval_service')
    @patch('app.services.rag_service.embedding_service')
    def test_process_query_success(self, mock_embedding, mock_retrieval):
        """Test successful query processing"""
        # Mock dependencies
        mock_retrieval.search.return_value = [
            {
                'chunk_id': 'chunk1',
                'text': 'Test chunk',
                'metadata': {'page_number': 1},
                'score': 0.8,
                'rank': 1
            }
        ]
        
        # Mock LLM response
        with patch.object(self.rag_service, 'call_llm') as mock_llm:
            mock_llm.return_value = """ANSWER: Test answer
SIMPLE_EXPLANATION: Simple explanation
KEY_FACTS: 
- Fact 1
CITATIONS: [DOC 1]
CONFIDENCE: HIGH"""
            
            # Mock database session
            mock_db = Mock()
            mock_query = Mock()
            mock_db.query.return_value = mock_query
            mock_query.filter.return_value.first.return_value = None
            mock_db.add.return_value = None
            mock_db.commit.return_value = None
            
            result = self.rag_service.process_query(mock_db, "Test query")
            
            assert 'answer' in result
            assert 'simple_explanation' in result
            assert result['confidence'] > 0
            assert 'retrieved_chunks' in result
