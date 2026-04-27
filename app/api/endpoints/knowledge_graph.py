from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from pydantic import BaseModel
from ...core.database import get_db
from ...services.knowledge_graph_service import knowledge_graph_service

router = APIRouter()


class GraphNode(BaseModel):
    id: str
    name: str
    type: str
    value: Optional[str]
    chunk_id: str


class GraphEdge(BaseModel):
    source: str
    target: str
    relation_type: str
    weight: float
    chunk_id: str


class GraphDataResponse(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    stats: dict


class EntityResponse(BaseModel):
    id: str
    name: str
    type: str
    value: Optional[str]
    chunk_id: str


@router.get("/graph", response_model=GraphDataResponse)
def get_knowledge_graph(
    entity_types: Optional[List[str]] = Query(None),
    db: Session = Depends(get_db)
):
    """Get knowledge graph data for visualization"""
    try:
        graph_data = knowledge_graph_service.get_graph_data(db, entity_types)
        return graph_data
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting graph data: {str(e)}")


@router.get("/entities/{entity_id}/neighbors")
def get_entity_neighbors(
    entity_id: str,
    depth: int = Query(2, ge=1, le=3),
    db: Session = Depends(get_db)
):
    """Get neighbors of an entity in the knowledge graph"""
    try:
        neighbors = knowledge_graph_service.get_entity_neighbors(db, entity_id, depth)
        return neighbors
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting entity neighbors: {str(e)}")


@router.get("/entities/search", response_model=List[EntityResponse])
def search_entities(
    query: str = Query(..., min_length=1),
    entity_types: Optional[List[str]] = Query(None),
    db: Session = Depends(get_db)
):
    """Search for entities in the knowledge graph"""
    try:
        entities = knowledge_graph_service.search_entities(db, query, entity_types)
        return entities
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error searching entities: {str(e)}")


@router.get("/stats")
def get_graph_stats(db: Session = Depends(get_db)):
    """Get knowledge graph statistics"""
    try:
        from ...models.document import KnowledgeGraph, GraphRelation
        
        # Entity counts by type
        entity_counts = {}
        entities = db.query(KnowledgeGraph).all()
        for entity in entities:
            entity_counts[entity.entity_type] = entity_counts.get(entity.entity_type, 0) + 1
        
        # Relation counts by type
        relation_counts = {}
        relations = db.query(GraphRelation).all()
        for relation in relations:
            relation_counts[relation.relation_type] = relation_counts.get(relation.relation_type, 0) + 1
        
        # Top entities by connections
        graph = knowledge_graph_service.build_graph_from_db(db)
        node_degrees = dict(graph.degree())
        top_nodes = sorted(node_degrees.items(), key=lambda x: x[1], reverse=True)[:10]
        
        top_entities = []
        for node_id, degree in top_nodes:
            if node_id in graph.nodes:
                node_data = graph.nodes[node_id]
                top_entities.append({
                    "id": node_id,
                    "name": node_data.get("name", ""),
                    "type": node_data.get("type", ""),
                    "connections": degree
                })
        
        return {
            "total_entities": len(entities),
            "total_relations": len(relations),
            "entity_counts": entity_counts,
            "relation_counts": relation_counts,
            "top_connected_entities": top_entities
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting graph stats: {str(e)}")
