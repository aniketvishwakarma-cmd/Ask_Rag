from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import logging
import uvicorn

from .core.database import engine, Base
from .api.endpoints import documents, query, knowledge_graph
from .services.retrieval_service import retrieval_service
from .core.config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    # Startup
    logger.info("Starting RegIntel-RAG backend...")
    
    # Create database tables
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.error(f"Error creating database tables: {str(e)}")
        raise
    
    # Initialize retrieval service
    try:
        from .core.database import SessionLocal
        db = SessionLocal()
        retrieval_service.refresh_index(db)
        db.close()
        logger.info("Retrieval service initialized")
    except Exception as e:
        logger.warning(f"Could not initialize retrieval index: {str(e)}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down RegIntel-RAG backend...")


# Create FastAPI app
app = FastAPI(
    title="RegIntel-RAG API",
    description="Regulatory Compliance RAG Platform for RBI/CICRA/CIBIL",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(query.router, prefix="/api/query", tags=["query"])
app.include_router(knowledge_graph.router, prefix="/api/knowledge-graph", tags=["knowledge-graph"])


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "RegIntel-RAG API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check database connection
        from .core.database import SessionLocal
        from sqlalchemy import text
        db = SessionLocal()
        db.execute(text("SELECT 1"))
        db.close()
        
        # Check Redis connection
        from .core.database import redis_client
        redis_status = "connected" if redis_client else "not_available"
        if redis_client:
            redis_client.ping()
        
        return {
            "status": "healthy",
            "database": "connected",
            "redis": redis_status,
            "retrieval_service": "initialized" if retrieval_service.bm25_index else "not_initialized"
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=503, detail=f"Service unavailable: {str(e)}")


@app.get("/api/stats")
async def get_system_stats():
    """Get system statistics"""
    try:
        from .core.database import SessionLocal
        from .models.document import Document, DocumentChunk, QueryLog, AuditLog
        
        db = SessionLocal()
        
        stats = {
            "documents": db.query(Document).count(),
            "chunks": db.query(DocumentChunk).count(),
            "queries": db.query(QueryLog).count(),
            "audit_logs": db.query(AuditLog).count(),
            "retrieval_index": {
                "initialized": retrieval_service.bm25_index is not None,
                "chunks_indexed": len(retrieval_service.chunk_ids) if retrieval_service.bm25_index else 0
            }
        }
        
        db.close()
        return stats
        
    except Exception as e:
        logger.error(f"Error getting system stats: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting stats: {str(e)}")


# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.log_level.lower()
    )
