import re
import json
import uuid
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import openai
import anthropic
from sqlalchemy.orm import Session
from ..models.document import DocumentChunk, AuditLog, QueryLog, RetrievedChunk
from ..core.config import settings
from .embedding_service import embedding_service
from .retrieval_service import retrieval_service
import logging

logger = logging.getLogger(__name__)


class RAGService:
    def __init__(self):
        self.openai_client = None
        self.anthropic_client = None
        
        if settings.openai_api_key:
            self.openai_client = openai.OpenAI(api_key=settings.openai_api_key)
            
        if settings.anthropic_api_key:
            self.anthropic_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def deduplicate_chunks(self, retrieved_chunks: List[Dict]) -> List[Dict]:
        """Remove duplicate retrieved chunks while preserving the highest score."""
        unique_chunks = {}

        for chunk in retrieved_chunks:
            text = chunk.get("text", "")
            normalized_text = re.sub(r"\s+", " ", text).strip().lower()
            dedupe_key = normalized_text or chunk.get("chunk_id")
            existing = unique_chunks.get(dedupe_key)

            if not existing or chunk.get("score", 0) > existing.get("score", 0):
                unique_chunks[dedupe_key] = chunk

        deduped_chunks = sorted(
            unique_chunks.values(),
            key=lambda chunk: chunk.get("score", 0),
            reverse=True
        )

        for index, chunk in enumerate(deduped_chunks, 1):
            chunk["rank"] = index

        return deduped_chunks

    def calculate_retrieval_confidence(self, retrieved_chunks: List[Dict]) -> float:
        """Estimate context quality from the retrieved chunk scores."""
        if not retrieved_chunks:
            return 0.0

        top_scores = [max(0.0, float(chunk.get("score", 0) or 0)) for chunk in retrieved_chunks[:5]]
        avg_score = sum(top_scores) / len(top_scores)

        # RRF scores are usually small, so scale them into a useful 0-1 prompt signal.
        score_confidence = min(1.0, avg_score * 30)
        coverage_confidence = min(1.0, len(retrieved_chunks) / max(1, settings.top_k_final))

        return round((score_confidence * 0.75) + (coverage_confidence * 0.25), 3)

    def format_chunks(self, retrieved_chunks: List[Dict]) -> str:
        """Format retrieved chunks for the user message."""
        formatted_chunks = []

        for i, chunk in enumerate(retrieved_chunks, 1):
            metadata = chunk.get("metadata", {})
            formatted_chunks.append(f"""[DOC {i}]
Source: {metadata.get('document_id', 'Unknown')}
Chapter: {metadata.get('chapter', 'N/A')}
Section: {metadata.get('section', 'N/A')}
Clause: {metadata.get('clause_ref', 'N/A')}
Page: {metadata.get('page_number', 'N/A')}
Retrieval Score: {chunk.get('score', 0)}

{chunk.get('text', '')}""")

        return "\n\n".join(formatted_chunks)

    def build_prompt(
        self,
        query: str,
        retrieved_chunks: List[Dict],
        confidence: Optional[float] = None
    ) -> Tuple[str, str]:
        """Build separate system and user messages for grounded JSON answers."""
        deduped_chunks = self.deduplicate_chunks(retrieved_chunks)
        confidence = self.calculate_retrieval_confidence(deduped_chunks) if confidence is None else confidence

        system_prompt = """You are a regulatory compliance expert for RBI/CICRA/CIBIL regulations. Answer ONLY from the retrieved regulatory chunks.

STRICT RULES:
1. Every claim must be supported by citations from the retrieved chunks.
2. No citation = no answer.
3. Do not guess, infer beyond the chunks, or use outside knowledge.
4. Do not mix different regulatory frameworks.
5. Do not mix CI and CIC obligations.
6. Every amount, date, duration, threshold, or entity mentioned must exist in the cited chunks.
7. Use citations exactly as DOC labels, for example "DOC 1".

Return only valid JSON. Do not wrap it in markdown.

FORMAT A - use when the chunks contain enough evidence:
{
  "answer": "Detailed answer with citations like [DOC 1].",
  "simple_explanation": "Plain-language explanation.",
  "key_facts": ["Fact with citation [DOC 1]."],
  "citations": ["DOC 1"],
  "confidence": "HIGH or MEDIUM or LOW"
}

FORMAT B - use when the chunks do not contain enough evidence:
{
  "answer": "INSUFFICIENT EVIDENCE: The provided documents do not contain enough information to answer this question.",
  "simple_explanation": "I could not find enough relevant information in the uploaded documents.",
  "key_facts": [],
  "citations": [],
  "confidence": "LOW"
}"""

        user_message = f"""USER QUERY: {query}

RETRIEVED CHUNKS:
{self.format_chunks(deduped_chunks)}

CONFIDENCE SCORE CALCULATED: {confidence}

Now return the appropriate FORMAT A or FORMAT B JSON response."""

        return system_prompt, user_message
    
    def generate_strict_grounded_prompt(self, query: str, retrieved_chunks: List[Dict]) -> str:
        """Generate a strict grounded prompt for the LLM"""
        system_prompt, user_message = self.build_prompt(query, retrieved_chunks)
        
        prompt = f"""You are a regulatory compliance expert for RBI/CICRA/CIBIL regulations. Your task is to answer questions based ONLY on the provided regulatory documents.

STRICT RULES:
1. You MUST answer ONLY using information from the provided documents
2. Every claim MUST be supported by specific citations from the documents
2a. No citation = no answer
3. If information is insufficient, respond with "INSUFFICIENT EVIDENCE: The provided documents do not contain enough information to answer this question."
4. Do NOT mix different regulatory frameworks (e.g., consumer compensation vs regulatory penalty)
5. Do NOT mix CI and CIC regulations
6. Every amount, date, or duration mentioned MUST exist in the cited documents
7. Use the format [DOC X] to cite sources where X is the document number

{user_message}

Provide your answer in this format:

ANSWER: [Your answer here]

SIMPLE_EXPLANATION: [Explain in simple terms for a non-expert]

KEY_FACTS: [List 3-5 key facts from your answer]

CITATIONS: [List all document numbers you cited, e.g., [DOC 1], [DOC 2], [DOC 3]]

CONFIDENCE: [HIGH/MEDIUM/LOW - based on how well the documents support your answer]

IMPORTANT: If you cannot find sufficient evidence in the documents, you MUST respond with "INSUFFICIENT EVIDENCE" instead of guessing."""
        
        return prompt
    
    def extract_citations_from_response(self, response: str) -> List[str]:
        """Extract citation references from LLM response"""
        bracketed_citations = re.findall(r'\[DOC\s+(\d+)\]', response, re.IGNORECASE)
        json_style_citations = re.findall(r'\bDOC\s+(\d+)\b', response, re.IGNORECASE)
        citations = bracketed_citations + json_style_citations
        return list(dict.fromkeys(citations))
    
    def verify_citations(self, response: str, retrieved_chunks: List[Dict]) -> Dict:
        """Verify that all claims in response are supported by cited documents"""
        citations = self.extract_citations_from_response(response)
        verification_result = {
            'valid_citations': [],
            'invalid_citations': [],
            'missing_citations': [],
            'hallucination_flags': []
        }
        
        # Check if citations are valid
        for citation in citations:
            doc_num = int(citation)
            if 1 <= doc_num <= len(retrieved_chunks):
                verification_result['valid_citations'].append(citation)
            else:
                verification_result['invalid_citations'].append(citation)
                verification_result['hallucination_flags'].append(f"Invalid citation [DOC {doc_num}]")
        
        # Check for specific claims that need verification
        claims_to_verify = self._extract_claims_for_verification(response)
        
        for claim in claims_to_verify:
            claim_supported = False
            for citation in citations:
                doc_num = int(citation) - 1  # Convert to 0-based index
                if doc_num < len(retrieved_chunks):
                    chunk_text = retrieved_chunks[doc_num]['text'].lower()
                    if claim.lower() in chunk_text:
                        claim_supported = True
                        break
            
            if not claim_supported:
                verification_result['hallucination_flags'].append(f"Unverified claim: {claim}")
        
        return verification_result
    
    def _extract_claims_for_verification(self, response: str) -> List[str]:
        """Extract specific claims that need citation verification"""
        claims = []
        
        # Extract amounts
        amount_pattern = r'₹[\d,]+(?:\.\d{2})?|[\d,]+(?:\.\d{2})?\s*(?:rupees|Rs\.|crore|lakh|million|billion)'
        amounts = re.findall(amount_pattern, response, re.IGNORECASE)
        claims.extend(amounts)
        
        # Extract dates
        date_pattern = r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{2,4}[-/]\d{1,2}[-/]\d{1,2}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}'
        dates = re.findall(date_pattern, response, re.IGNORECASE)
        claims.extend(dates)
        
        # Extract durations
        duration_pattern = r'\d+\s*(?:days|months|years|weeks|hours|minutes)'
        durations = re.findall(duration_pattern, response, re.IGNORECASE)
        claims.extend(durations)
        
        # Extract percentages
        percentage_pattern = r'\d+(?:\.\d+)?%'
        percentages = re.findall(percentage_pattern, response)
        claims.extend(percentages)
        
        return claims
    
    def calculate_confidence_score(self, response: str, retrieved_chunks: List[Dict], 
                                 verification_result: Dict) -> float:
        """Calculate confidence score based on various factors"""
        confidence = 0.0
        
        # Base confidence from retrieval scores
        if retrieved_chunks:
            avg_retrieval_score = sum(chunk.get('score', 0) for chunk in retrieved_chunks) / len(retrieved_chunks)
            confidence += avg_retrieval_score * 0.3
        
        # Citation quality
        total_citations = len(verification_result['valid_citations']) + len(verification_result['invalid_citations'])
        if total_citations > 0:
            citation_ratio = len(verification_result['valid_citations']) / total_citations
            confidence += citation_ratio * 0.4
        
        # Hallucination penalty
        if verification_result['hallucination_flags']:
            hallucination_penalty = min(0.5, len(verification_result['hallucination_flags']) * 0.1)
            confidence -= hallucination_penalty
        
        # Response completeness
        if "INSUFFICIENT EVIDENCE" in response:
            confidence = 0.1
        elif len(response) > 200:  # Reasonable length response
            confidence += 0.1
        
        return min(1.0, max(0.0, confidence))
    
    def call_llm(
        self,
        prompt: str,
        model: str = "claude-sonnet-4-20250514",
        system_prompt: str = "You are a regulatory compliance expert."
    ) -> str:
        """Call LLM API"""
        try:
            if model.startswith("gpt") and self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=1000,
                    temperature=0.1
                )
                return response.choices[0].message.content
            
            elif model.startswith("claude") and self.anthropic_client:
                response = self.anthropic_client.messages.create(
                    model=model,
                    max_tokens=1000,
                    temperature=0.1,
                    messages=[
                        {"role": "user", "content": f"{system_prompt}\n\n{prompt}"}
                    ]
                )
                return self._extract_anthropic_text(response)
            
            else:
                raise ValueError(f"Model {model} not available")
        
        except Exception as e:
            provider_error = self._format_provider_error(e)
            logger.error(f"Error calling LLM: {provider_error}")
            return (
                f"ERROR: AI provider request failed: {provider_error}. "
                "Please check the configured API key, selected model, and account billing/access."
            )
    
    def process_query(self, db: Session, query: str, source_filters: Optional[List[str]] = None,
                     model: str = "claude-sonnet-4-20250514") -> Dict:
        """Main method to process a query end-to-end"""
        start_time = datetime.utcnow()
        query_log = None
        
        try:
            # Create query log
            query_log = QueryLog(user_query=query, source_filters=source_filters)
            db.add(query_log)
            db.commit()
            
            # Retrieve relevant chunks
            retrieved_chunks = retrieval_service.search(
                db=db,
                query=query,
                source_filters=source_filters,
                top_k=settings.top_k_final
            )
            
            if not retrieved_chunks:
                return {
                    "answer": "INSUFFICIENT EVIDENCE: No relevant documents found for your query.",
                    "simple_explanation": "I couldn't find any relevant information in the uploaded documents.",
                    "key_facts": [],
                    "citations": [],
                    "confidence": 0.1,
                    "retrieved_chunks": [],
                    "verification": {"valid_citations": [], "invalid_citations": [], "hallucination_flags": []},
                    "query_log_id": str(query_log.id)
                }
            
            # Generate grounded prompt
            deduped_chunks = self.deduplicate_chunks(retrieved_chunks)
            retrieval_confidence = self.calculate_retrieval_confidence(deduped_chunks)
            system_prompt, prompt = self.build_prompt(query, deduped_chunks, retrieval_confidence)
            
            # Get LLM response
            response = self.call_llm(prompt, model, system_prompt)
            
            # Verify citations
            verification_result = self.verify_citations(response, deduped_chunks)
            
            # Calculate confidence
            confidence = self.calculate_confidence_score(response, deduped_chunks, verification_result)
            
            # Parse structured response
            parsed_response = self._parse_structured_response(response)
            
            # Store retrieved chunks
            for i, chunk in enumerate(deduped_chunks):
                retrieved_chunk = RetrievedChunk(
                    query_log_id=query_log.id,
                    chunk_id=self._coerce_uuid(chunk['chunk_id']),
                    retrieval_method="hybrid",
                    score=chunk['score'],
                    rank=i + 1
                )
                db.add(retrieved_chunk)
            
            # Create audit log
            audit_log = AuditLog(
                query_log_id=query_log.id,
                user_query=query,
                retrieved_chunks=[chunk['chunk_id'] for chunk in deduped_chunks],
                final_prompt=f"SYSTEM:\n{system_prompt}\n\nUSER:\n{prompt}",
                model_response=response,
                citations=verification_result['valid_citations'],
                confidence_score=confidence,
                hallucination_flags=verification_result['hallucination_flags'],
                answer_quality=self._determine_answer_quality(confidence, verification_result),
                model_used=model,
                response_time_ms=(datetime.utcnow() - start_time).total_seconds() * 1000
            )
            db.add(audit_log)
            db.commit()
            
            return {
                **parsed_response,
                "confidence": confidence,
                "retrieved_chunks": deduped_chunks,
                "verification": verification_result,
                "query_log_id": str(query_log.id),
                "audit_log_id": str(audit_log.id)
            }
            
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            db.rollback()
            return {
                "answer": "ERROR: An error occurred while processing your query.",
                "simple_explanation": "Something went wrong. Please try again.",
                "key_facts": [],
                "citations": [],
                "confidence": 0.0,
                "retrieved_chunks": [],
                "verification": {"valid_citations": [], "invalid_citations": [], "hallucination_flags": [str(e)]},
                "query_log_id": str(query_log.id) if query_log else "",
                "error": str(e)
            }

    def _coerce_uuid(self, value):
        """Convert UUID-looking values before assigning to SQLAlchemy UUID columns."""
        if isinstance(value, uuid.UUID):
            return value
        try:
            return uuid.UUID(str(value))
        except ValueError:
            return value

    def _format_provider_error(self, error: Exception) -> str:
        """Return a readable provider error without leaking credentials."""
        message = str(error).strip() or error.__class__.__name__
        message = re.sub(r"sk-[A-Za-z0-9_\-]+", "sk-***", message)
        return message[:1000]

    def _extract_anthropic_text(self, response) -> str:
        """Extract text from Anthropic Messages API responses."""
        text_parts = []
        for block in getattr(response, "content", []) or []:
            block_text = getattr(block, "text", None)
            if block_text:
                text_parts.append(block_text)

        return "\n".join(text_parts).strip()
    
    def _parse_structured_response(self, response: str) -> Dict:
        """Parse structured response from LLM"""
        parsed = {
            "answer": "",
            "simple_explanation": "",
            "key_facts": [],
            "citations": []
        }
        
        try:
            json_response = self._extract_json_response(response)
            if json_response:
                parsed["answer"] = str(json_response.get("answer", "")).strip()
                parsed["simple_explanation"] = str(json_response.get("simple_explanation", "")).strip()

                key_facts = json_response.get("key_facts", [])
                if isinstance(key_facts, list):
                    parsed["key_facts"] = [str(fact).strip() for fact in key_facts if str(fact).strip()]
                elif key_facts:
                    parsed["key_facts"] = [str(key_facts).strip()]

                citations = json_response.get("citations", [])
                if isinstance(citations, list):
                    parsed["citations"] = [str(cit).strip().strip("[]") for cit in citations if str(cit).strip()]
                elif citations:
                    parsed["citations"] = [str(citations).strip().strip("[]")]

                return parsed

            # Extract ANSWER
            answer_match = re.search(r'ANSWER:\s*(.*?)(?=SIMPLE_EXPLANATION:|$)', response, re.DOTALL | re.IGNORECASE)
            if answer_match:
                parsed["answer"] = answer_match.group(1).strip()
            
            # Extract SIMPLE_EXPLANATION
            explanation_match = re.search(r'SIMPLE_EXPLANATION:\s*(.*?)(?=KEY_FACTS:|$)', response, re.DOTALL | re.IGNORECASE)
            if explanation_match:
                parsed["simple_explanation"] = explanation_match.group(1).strip()
            
            # Extract KEY_FACTS
            facts_match = re.search(r'KEY_FACTS:\s*(.*?)(?=CITATIONS:|$)', response, re.DOTALL | re.IGNORECASE)
            if facts_match:
                facts_text = facts_match.group(1).strip()
                parsed["key_facts"] = [fact.strip() for fact in facts_text.split('\n') if fact.strip()]
            
            # Extract CITATIONS
            citations_match = re.search(r'CITATIONS:\s*(.*?)(?=CONFIDENCE:|$)', response, re.DOTALL | re.IGNORECASE)
            if citations_match:
                citations_text = citations_match.group(1).strip()
                parsed["citations"] = [
                    cit.strip().strip("[]")
                    for cit in citations_text.split(',')
                    if cit.strip()
                ]
            
            # Handle insufficient evidence case
            if "INSUFFICIENT EVIDENCE" in response:
                parsed["answer"] = response.strip()
                parsed["simple_explanation"] = "The provided documents do not contain enough information to answer this question."
                parsed["key_facts"] = []
                parsed["citations"] = []

            if not parsed["answer"]:
                parsed["answer"] = response.strip() or "ERROR: Empty response received from the AI provider."

            if not parsed["simple_explanation"]:
                if parsed["answer"].startswith("ERROR:"):
                    parsed["simple_explanation"] = (
                        "The documents were retrieved, but the AI provider did not return a usable answer. "
                        "Check the backend logs for the provider error."
                    )
                else:
                    parsed["simple_explanation"] = parsed["answer"]
        
        except Exception as e:
            logger.error(f"Error parsing structured response: {str(e)}")
            parsed["answer"] = response  # Fallback to raw response
            parsed["simple_explanation"] = response
        
        return parsed

    def _extract_json_response(self, response: str) -> Optional[Dict]:
        """Extract a JSON object from a model response."""
        stripped_response = response.strip()
        if stripped_response.startswith("```"):
            stripped_response = re.sub(r"^```(?:json)?\s*", "", stripped_response, flags=re.IGNORECASE)
            stripped_response = re.sub(r"\s*```$", "", stripped_response)

        try:
            parsed_response = json.loads(stripped_response)
            return parsed_response if isinstance(parsed_response, dict) else None
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"\{.*\}", stripped_response, re.DOTALL)
        if not json_match:
            return None

        try:
            parsed_response = json.loads(json_match.group(0))
            return parsed_response if isinstance(parsed_response, dict) else None
        except json.JSONDecodeError:
            return None
    
    def _determine_answer_quality(self, confidence: float, verification: Dict) -> str:
        """Determine answer quality based on confidence and verification"""
        if confidence >= 0.8 and not verification['hallucination_flags']:
            return "high"
        elif confidence >= 0.6 and len(verification['hallucination_flags']) <= 1:
            return "medium"
        elif confidence >= 0.3:
            return "low"
        else:
            return "insufficient_evidence"


# Singleton instance
rag_service = RAGService()
