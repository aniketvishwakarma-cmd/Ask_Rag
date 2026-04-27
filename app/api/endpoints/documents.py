from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks
from sqlalchemy.orm import Session
from typing import Optional, List
import os
import uuid
import logging
from datetime import datetime
from pydantic import BaseModel
from ...models.document import Document, DocumentChunk
from ...core.database import SessionLocal, get_db
from ...services.pdf_processor import PDFProcessor
from ...services.embedding_service import embedding_service
from ...services.retrieval_service import retrieval_service
from ...services.knowledge_graph_service import knowledge_graph_service
from ...core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter()


class DocumentResponse(BaseModel):
    id: str
    filename: str
    original_filename: str
    source_type: str
    title: Optional[str] = None
    file_size: Optional[int] = 0
    page_count: Optional[int] = 0
    upload_date: datetime
    processed_date: Optional[datetime] = None
    status: str
    chunk_count: int = 0
    processing_stage: Optional[str] = None
    processing_progress: int = 0
    markdown_path: Optional[str] = None

    class Config:
        from_attributes = True


class ChunkResponse(BaseModel):
    id: str
    document_id: str
    chapter: Optional[str] = None
    section: Optional[str] = None
    clause_ref: Optional[str] = None
    page_number: Optional[int] = None
    chunk_index: int
    text: str
    token_count: Optional[int] = 0

    class Config:
        from_attributes = True


class DocumentProgressResponse(BaseModel):
    id: str
    status: str
    processing_stage: Optional[str] = None
    processing_progress: int = 0
    chunk_count: int = 0
    total_chunks: int = 0
    embedded_chunks: int = 0
    graph_processed_chunks: int = 0
    page_count: Optional[int] = 0
    markdown_path: Optional[str] = None
    processing_error: Optional[str] = None


def parse_document_uuid(document_id: str) -> uuid.UUID:
    """Convert path parameter to UUID and return a 400 for invalid values."""
    try:
        return uuid.UUID(document_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid document ID") from exc


def get_document_metadata(document: Document) -> dict:
    """Return document metadata as a dict."""
    return document.document_metadata or {}


def build_document_response(document: Document, chunk_count: int) -> DocumentResponse:
    """Build API response for document list/detail views."""
    metadata = get_document_metadata(document)
    return DocumentResponse(
        id=str(document.id),
        filename=document.filename,
        original_filename=document.original_filename,
        source_type=document.source_type,
        title=document.title,
        file_size=document.file_size or 0,
        page_count=document.page_count or 0,
        upload_date=document.upload_date,
        processed_date=document.processed_date,
        status=document.status,
        chunk_count=chunk_count,
        processing_stage=metadata.get("processing_stage"),
        processing_progress=int(metadata.get("processing_progress", 0) or 0),
        markdown_path=metadata.get("markdown_path"),
    )


def build_document_progress_response(document: Document, db: Session) -> DocumentProgressResponse:
    """Build progress response for a single document."""
    metadata = get_document_metadata(document)
    chunk_count = db.query(DocumentChunk).filter(DocumentChunk.document_id == document.id).count()
    total_chunks = int(metadata.get("total_chunks", chunk_count) or chunk_count or 0)

    return DocumentProgressResponse(
        id=str(document.id),
        status=document.status,
        processing_stage=metadata.get("processing_stage"),
        processing_progress=int(metadata.get("processing_progress", 0) or 0),
        chunk_count=chunk_count,
        total_chunks=total_chunks,
        embedded_chunks=int(metadata.get("embedded_chunks", 0) or 0),
        graph_processed_chunks=int(metadata.get("graph_processed_chunks", 0) or 0),
        page_count=document.page_count or 0,
        markdown_path=metadata.get("markdown_path"),
        processing_error=metadata.get("processing_error"),
    )


def update_document_progress(
    document: Document,
    db: Session,
    *,
    progress: int,
    stage: str,
    status: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
) -> None:
    """Persist progress updates for long-running background processing."""
    metadata = {
        **get_document_metadata(document),
        "processing_progress": max(0, min(100, progress)),
        "processing_stage": stage,
        "last_updated_at": datetime.utcnow().isoformat(),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    document.document_metadata = metadata
    if status:
        document.status = status

    db.commit()


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    source_type: str = "RBI_MASTER",
    title: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Upload and process a PDF document"""
    
    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    # Validate file size
    if file.size > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File size exceeds {settings.max_file_size_mb}MB limit")
    
    # Validate source type
    valid_source_types = ["RBI_MASTER", "CICRA", "RBI_CIRCULAR", "SOP"]
    if source_type not in valid_source_types:
        raise HTTPException(status_code=400, detail=f"Invalid source type. Must be one of: {valid_source_types}")
    
    try:
        # Create document record
        document = Document(
            filename=f"{uuid.uuid4()}.pdf",
            original_filename=file.filename,
            source_type=source_type,
            title=title,
            file_size=file.size,
            status="uploaded",
            document_metadata={
                "processing_progress": 5,
                "processing_stage": "Upload complete, waiting to start processing",
                "total_chunks": 0,
                "embedded_chunks": 0,
                "graph_processed_chunks": 0,
            }
        )
        db.add(document)
        db.commit()
        
        # Save file
        upload_dir = "uploads"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, document.filename)
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Process document in background
        background_tasks.add_task(process_document_task, document.id, file_path)
        
        # Return proper response with UUID conversion
        document_response = build_document_response(document, 0)
        
        return document_response
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error uploading document: {str(e)}")


async def process_document_task(document_id: uuid.UUID, file_path: str):
    """Background task to process document"""
    db = SessionLocal()
    try:
        # Get document
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            logger.error(f"Document not found for background processing: {document_id}")
            return
        
        # Update status
        update_document_progress(
            document,
            db,
            progress=10,
            stage="Extracting text from PDF",
            status="processing"
        )
        
        # Process PDF
        pdf_processor = PDFProcessor(
            max_chunk_size=settings.max_chunk_size,
            overlap=settings.chunk_overlap
        )
        
        chunks, metadata = pdf_processor.process_pdf(file_path)
        update_document_progress(
            document,
            db,
            progress=30,
            stage=f"Text extracted from {metadata.get('page_count', 0)} pages",
            extra_metadata={"page_count": metadata.get("page_count", 0)}
        )

        full_text, _ = pdf_processor.extract_text_from_pdf(file_path)
        markdown_text = pdf_processor.convert_text_to_markdown(full_text, document.title or document.original_filename)
        markdown_dir = "markdown"
        markdown_path = os.path.join(markdown_dir, f"{document.filename}.md")
        pdf_processor.save_markdown(markdown_text, markdown_path)
        update_document_progress(
            document,
            db,
            progress=40,
            stage="Creating markdown file",
            extra_metadata={"markdown_path": markdown_path}
        )
        
        # Update document metadata
        document.page_count = metadata.get('page_count', 0)
        document.processed_date = datetime.utcnow()
        update_document_progress(
            document,
            db,
            progress=50,
            stage=f"Chunking document into sections ({len(chunks)} chunks found)",
            extra_metadata={
                "total_chunks": len(chunks),
                "embedded_chunks": 0,
                "graph_processed_chunks": 0,
                "markdown_path": markdown_path,
                "markdown_created_at": datetime.utcnow().isoformat()
            }
        )

        if not chunks:
            raise ValueError("No chunks were created from the uploaded PDF")

        # Create chunks with embeddings
        chunk_texts = [chunk[0] for chunk in chunks]
        embeddings = embedding_service.encode_texts(chunk_texts)
        
        for i, ((text, chunk_metadata), embedding) in enumerate(zip(chunks, embeddings)):
            document_chunk = DocumentChunk(
                document_id=document_id,
                chapter=chunk_metadata.chapter,
                section=chunk_metadata.section,
                clause_ref=chunk_metadata.clause_ref,
                page_number=chunk_metadata.page_number,
                chunk_index=i,
                text=text,
                token_count=len(text.split()),
                embedding=embedding
            )
            db.add(document_chunk)

            if (i + 1) % 10 == 0 or i == len(chunks) - 1:
                embed_progress = 55 + int(((i + 1) / len(chunks)) * 20)
                update_document_progress(
                    document,
                    db,
                    progress=embed_progress,
                    stage=f"Embedding chunks ({i + 1}/{len(chunks)})",
                    extra_metadata={
                        "total_chunks": len(chunks),
                        "embedded_chunks": i + 1,
                    }
                )

        db.commit()
        update_document_progress(
            document,
            db,
            progress=80,
            stage="Embeddings created successfully",
            extra_metadata={
                "total_chunks": len(chunks),
                "embedded_chunks": len(chunks),
            }
        )
        
        # Process knowledge graph
        all_chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).all()
        total_chunks = len(all_chunks)
        for i, chunk in enumerate(all_chunks):
            knowledge_graph_service.process_chunk(db, chunk)

            if total_chunks and ((i + 1) % 10 == 0 or i == total_chunks - 1):
                graph_progress = 82 + int(((i + 1) / total_chunks) * 13)
                update_document_progress(
                    document,
                    db,
                    progress=graph_progress,
                    stage=f"Building knowledge graph ({i + 1}/{total_chunks})",
                    extra_metadata={
                        "total_chunks": total_chunks,
                        "embedded_chunks": total_chunks,
                        "graph_processed_chunks": i + 1,
                    }
                )

        db.commit()
        
        # Update status
        update_document_progress(
            document,
            db,
            progress=98,
            stage="Finalizing document indexes",
            extra_metadata={
                "total_chunks": total_chunks,
                "embedded_chunks": total_chunks,
                "graph_processed_chunks": total_chunks,
            }
        )
        
        # Refresh retrieval index
        retrieval_service.refresh_index(db)
        update_document_progress(
            document,
            db,
            progress=100,
            stage="Processing completed",
            status="completed",
            extra_metadata={
                "total_chunks": total_chunks,
                "embedded_chunks": total_chunks,
                "graph_processed_chunks": total_chunks,
                "processing_error": None,
            }
        )
        
    except Exception as e:
        # Update status to failed
        document = db.query(Document).filter(Document.id == document_id).first()
        if document:
            update_document_progress(
                document,
                db,
                progress=0,
                stage="Processing failed",
                status="failed",
                extra_metadata={
                    "embedded_chunks": int(get_document_metadata(document).get("embedded_chunks", 0) or 0),
                    "graph_processed_chunks": int(get_document_metadata(document).get("graph_processed_chunks", 0) or 0),
                    "processing_error": str(e),
                }
            )
        logger.error(f"Error processing document {document_id}: {str(e)}")
    finally:
        db.close()


@router.get("/", response_model=List[DocumentResponse])
def list_documents(
    source_type: Optional[str] = None,
    status: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """List documents with optional filtering"""
    query = db.query(Document)
    
    if source_type:
        query = query.filter(Document.source_type == source_type)
    
    if status:
        query = query.filter(Document.status == status)
    
    documents = query.offset(skip).limit(limit).all()
    
    # Convert to response format with proper UUID handling
    document_responses = []
    for doc in documents:
        chunk_count = db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).count()
        
        document_response = build_document_response(doc, chunk_count)
        document_responses.append(document_response)
    
    return document_responses


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, db: Session = Depends(get_db)):
    """Get document by ID"""
    document_uuid = parse_document_uuid(document_id)
    document = db.query(Document).filter(Document.id == document_uuid).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    # Add chunk count
    chunk_count = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_uuid).count()
    
    # Convert to response format with proper UUID handling
    document_response = build_document_response(document, chunk_count)
    
    return document_response


@router.get("/{document_id}/progress", response_model=DocumentProgressResponse)
def get_document_progress(document_id: str, db: Session = Depends(get_db)):
    """Get real-time processing progress for a document."""
    document_uuid = parse_document_uuid(document_id)
    document = db.query(Document).filter(Document.id == document_uuid).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")

    return build_document_progress_response(document, db)


@router.get("/{document_id}/chunks", response_model=List[ChunkResponse])
def get_document_chunks(
    document_id: str,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """Get chunks for a document"""
    document_uuid = parse_document_uuid(document_id)
    document = db.query(Document).filter(Document.id == document_uuid).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    chunks = db.query(DocumentChunk).filter(
        DocumentChunk.document_id == document_uuid
    ).offset(skip).limit(limit).all()
    
    # Convert to response format with proper UUID handling
    chunk_responses = []
    for chunk in chunks:
        chunk_response = ChunkResponse(
            id=str(chunk.id),
            document_id=str(chunk.document_id),
            chapter=chunk.chapter,
            section=chunk.section,
            clause_ref=chunk.clause_ref,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            token_count=chunk.token_count or 0
        )
        chunk_responses.append(chunk_response)
    
    return chunk_responses


@router.delete("/{document_id}")
def delete_document(document_id: str, db: Session = Depends(get_db)):
    """Delete a document and all its chunks"""
    logger.info(f"Delete request received for document: {document_id}")

    document_uuid = parse_document_uuid(document_id)
    document = db.query(Document).filter(Document.id == document_uuid).first()
    if not document:
        logger.warning(f"Document not found: {document_id}")
        raise HTTPException(status_code=404, detail="Document not found")
    
    logger.info(f"Found document: {document.filename}, proceeding with deletion")
    
    try:
        file_path = os.path.join("uploads", document.filename)

        # Delete document (chunks will be deleted via cascade)
        db.delete(document)
        db.commit()

        if os.path.exists(file_path):
            os.remove(file_path)
        
        # Refresh retrieval index
        retrieval_service.refresh_index(db)
        
        logger.info(f"Document deleted successfully: {document_id}")
        return {"message": "Document deleted successfully"}
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error deleting document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")


@router.post("/{document_id}/reprocess")
def reprocess_document(
    background_tasks: BackgroundTasks,
    document_id: str,
    db: Session = Depends(get_db)
):
    """Reprocess a document (re-parse and re-embed)"""
    document_uuid = parse_document_uuid(document_id)
    document = db.query(Document).filter(Document.id == document_uuid).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    
    try:
        # Delete existing chunks
        db.query(DocumentChunk).filter(DocumentChunk.document_id == document_uuid).delete()
        db.commit()
        
        # Reset status
        document.status = "uploaded"
        document.processed_date = None
        document.document_metadata = {
            **get_document_metadata(document),
            "processing_progress": 5,
            "processing_stage": "Reprocessing queued",
            "total_chunks": 0,
            "embedded_chunks": 0,
            "graph_processed_chunks": 0,
            "processing_error": None,
        }
        db.commit()
        
        # Get file path (assuming it's still in uploads)
        file_path = f"uploads/{document.filename}"
        
        if not os.path.exists(file_path):
            raise HTTPException(status_code=400, detail="Original file not found for reprocessing")
        
        # Process document in background
        background_tasks.add_task(process_document_task, document_uuid, file_path)
        
        return {"message": "Document reprocessing started"}
        
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Error reprocessing document: {str(e)}")
