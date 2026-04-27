from sqlalchemy import Column, Integer, String, Text, DateTime, Float, Boolean, ForeignKey, ARRAY, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import UUID
from datetime import datetime
import uuid
from ..core.database import Base


class Document(Base):
    __tablename__ = "documents"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    source_type = Column(String(50), nullable=False)  # RBI_MASTER, CICRA, RBI_CIRCULAR, SOP
    title = Column(Text)
    file_size = Column(Integer)
    page_count = Column(Integer)
    upload_date = Column(DateTime, default=datetime.utcnow)
    processed_date = Column(DateTime)
    status = Column(String(20), default="uploaded")  # uploaded, processing, completed, failed
    document_metadata = Column(JSON)
    
    # Relationships
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    audit_logs = relationship("AuditLog", back_populates="document")
    
    def __repr__(self):
        return f"<Document(id={self.id}, filename={self.filename}, source_type={self.source_type})>"


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"), nullable=False)
    chapter = Column(String(255))
    section = Column(String(255))
    clause_ref = Column(String(255))
    page_number = Column(Integer)
    chunk_index = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    token_count = Column(Integer)
    embedding = Column(JSON)  # Store as JSON array for SQLite compatibility
    
    # Relationships
    document = relationship("Document", back_populates="chunks")
    retrieved_chunks = relationship("RetrievedChunk", back_populates="chunk")
    
    def __repr__(self):
        return f"<DocumentChunk(id={self.id}, document_id={self.document_id}, page={self.page_number})>"


class QueryLog(Base):
    __tablename__ = "query_logs"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_query = Column(Text, nullable=False)
    source_filters = Column(JSON)  # Store as JSON array for SQLite compatibility
    response_time_ms = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    audit_log = relationship("AuditLog", back_populates="query", uselist=False)
    
    def __repr__(self):
        return f"<QueryLog(id={self.id}, query={self.user_query[:50]}...)"


class RetrievedChunk(Base):
    __tablename__ = "retrieved_chunks"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_log_id = Column(UUID(as_uuid=True), ForeignKey("query_logs.id"), nullable=False)
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("document_chunks.id"), nullable=False)
    retrieval_method = Column(String(20))  # bm25, vector, rerank
    score = Column(Float)
    rank = Column(Integer)
    
    # Relationships
    query_log = relationship("QueryLog")
    chunk = relationship("DocumentChunk", back_populates="retrieved_chunks")
    
    def __repr__(self):
        return f"<RetrievedChunk(id={self.id}, method={self.retrieval_method}, score={self.score})>"


class AuditLog(Base):
    __tablename__ = "audit_logs"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    query_log_id = Column(UUID(as_uuid=True), ForeignKey("query_logs.id"), nullable=False)
    document_id = Column(UUID(as_uuid=True), ForeignKey("documents.id"))
    
    # Query and Response
    user_query = Column(Text, nullable=False)
    retrieved_chunks = Column(JSON)  # Array of chunk IDs and metadata
    final_prompt = Column(Text)
    model_response = Column(Text)
    
    # Analysis
    citations = Column(JSON)  # Array of citation objects
    confidence_score = Column(Float)
    hallucination_flags = Column(JSON)  # Array of potential hallucinations
    answer_quality = Column(String(20))  # high, medium, low, insufficient_evidence
    
    # Metadata
    model_used = Column(String(50))
    tokens_used = Column(Integer)
    response_time_ms = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    query = relationship("QueryLog", back_populates="audit_log")
    document = relationship("Document", back_populates="audit_logs")
    
    def __repr__(self):
        return f"<AuditLog(id={self.id}, confidence={self.confidence_score}, quality={self.answer_quality})>"


class KnowledgeGraph(Base):
    __tablename__ = "knowledge_graph"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    entity_type = Column(String(50), nullable=False)  # regulation, entity, concept, amount, date
    entity_name = Column(String(255), nullable=False)
    entity_value = Column(Text)  # For amounts, dates, etc.
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("document_chunks.id"))
    graph_metadata = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    chunk = relationship("DocumentChunk")
    
    def __repr__(self):
        return f"<KnowledgeGraph(id={self.id}, type={self.entity_type}, name={self.entity_name})>"


class GraphRelation(Base):
    __tablename__ = "graph_relations"
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    source_entity_id = Column(UUID(as_uuid=True), ForeignKey("knowledge_graph.id"), nullable=False)
    target_entity_id = Column(UUID(as_uuid=True), ForeignKey("knowledge_graph.id"), nullable=False)
    relation_type = Column(String(50), nullable=False)  # regulates, applies_to, defines, mentions
    weight = Column(Float, default=1.0)
    chunk_id = Column(UUID(as_uuid=True), ForeignKey("document_chunks.id"))
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    source_entity = relationship("KnowledgeGraph", foreign_keys=[source_entity_id])
    target_entity = relationship("KnowledgeGraph", foreign_keys=[target_entity_id])
    chunk = relationship("DocumentChunk")
    
    def __repr__(self):
        return f"<GraphRelation(id={self.id}, type={self.relation_type}, weight={self.weight})>"
