from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel
from datetime import datetime
from ...core.database import get_db
from ...services.rag_service import rag_service
from ...models.document import AuditLog, QueryLog

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    source_filters: Optional[List[str]] = None
    model: str = "claude-sonnet-4-20250514"


class RetrievedChunkResponse(BaseModel):
    chunk_id: str
    text: str
    metadata: dict
    score: float
    rank: int


class QueryResponse(BaseModel):
    answer: str
    simple_explanation: str
    key_facts: List[str]
    citations: List[str]
    confidence: float
    retrieved_chunks: List[RetrievedChunkResponse]
    query_log_id: str
    audit_log_id: Optional[str] = None
    verification: dict
    error: Optional[str] = None


@router.post("/", response_model=QueryResponse)
def query_documents(
    request: QueryRequest,
    db: Session = Depends(get_db)
):
    """Query the RAG system"""
    try:
        # Validate source filters
        if request.source_filters:
            valid_source_types = ["RBI_MASTER", "CICRA", "RBI_CIRCULAR", "SOP"]
            for source_type in request.source_filters:
                if source_type not in valid_source_types:
                    raise HTTPException(
                        status_code=400, 
                        detail=f"Invalid source type '{source_type}'. Must be one of: {valid_source_types}"
                    )
        
        # Process query
        result = rag_service.process_query(
            db=db,
            query=request.query,
            source_filters=request.source_filters,
            model=request.model
        )
        
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@router.get("/history", response_model=List[dict])
def get_query_history(
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Get query history"""
    try:
        queries = db.query(QueryLog).order_by(
            QueryLog.created_at.desc()
        ).offset(skip).limit(limit).all()
        
        return [
            {
                "id": str(query.id),
                "user_query": query.user_query,
                "source_filters": query.source_filters,
                "response_time_ms": query.response_time_ms,
                "created_at": query.created_at
            }
            for query in queries
        ]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting query history: {str(e)}")


@router.get("/{query_id}/audit", response_model=dict)
def get_query_audit(query_id: str, db: Session = Depends(get_db)):
    """Get detailed audit log for a query"""
    try:
        audit_log = db.query(AuditLog).filter(AuditLog.query_log_id == query_id).first()
        if not audit_log:
            raise HTTPException(status_code=404, detail="Audit log not found")
        
        return {
            "id": str(audit_log.id),
            "query_log_id": str(audit_log.query_log_id),
            "user_query": audit_log.user_query,
            "retrieved_chunks": audit_log.retrieved_chunks,
            "final_prompt": audit_log.final_prompt,
            "model_response": audit_log.model_response,
            "citations": audit_log.citations,
            "confidence_score": audit_log.confidence_score,
            "hallucination_flags": audit_log.hallucination_flags,
            "answer_quality": audit_log.answer_quality,
            "model_used": audit_log.model_used,
            "tokens_used": audit_log.tokens_used,
            "response_time_ms": audit_log.response_time_ms,
            "created_at": audit_log.created_at
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting audit log: {str(e)}")


@router.get("/audit/logs", response_model=List[dict])
def get_audit_logs(
    answer_quality: Optional[str] = None,
    confidence_min: Optional[float] = None,
    confidence_max: Optional[float] = None,
    skip: int = 0,
    limit: int = 50,
    db: Session = Depends(get_db)
):
    """Get audit logs with filtering"""
    try:
        query = db.query(AuditLog)
        
        if answer_quality:
            query = query.filter(AuditLog.answer_quality == answer_quality)
        
        if confidence_min is not None:
            query = query.filter(AuditLog.confidence_score >= confidence_min)
        
        if confidence_max is not None:
            query = query.filter(AuditLog.confidence_score <= confidence_max)
        
        audit_logs = query.order_by(AuditLog.created_at.desc()).offset(skip).limit(limit).all()
        
        return [
            {
                "id": str(audit.id),
                "query_log_id": str(audit.query_log_id),
                "user_query": audit.user_query[:100] + "..." if len(audit.user_query) > 100 else audit.user_query,
                "confidence_score": audit.confidence_score,
                "answer_quality": audit.answer_quality,
                "model_used": audit.model_used,
                "hallucination_flags_count": len(audit.hallucination_flags) if audit.hallucination_flags else 0,
                "created_at": audit.created_at
            }
            for audit in audit_logs
        ]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting audit logs: {str(e)}")


@router.post("/review/{audit_id}")
def review_low_confidence_answer(
    audit_id: str,
    approved: bool,
    reviewer_notes: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Review and approve/reject low confidence answers"""
    try:
        audit_log = db.query(AuditLog).filter(AuditLog.id == audit_id).first()
        if not audit_log:
            raise HTTPException(status_code=404, detail="Audit log not found")
        
        # Update audit log with review information
        if not audit_log.metadata:
            audit_log.metadata = {}
        
        audit_log.metadata.update({
            "reviewed": True,
            "approved": approved,
            "reviewer_notes": reviewer_notes,
            "review_date": datetime.utcnow().isoformat()
        })
        
        db.commit()
        
        return {"message": f"Answer {'approved' if approved else 'rejected'} successfully"}
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error reviewing answer: {str(e)}")
