import re
import networkx as nx
from typing import List, Dict, Tuple, Optional, Set
from sqlalchemy.orm import Session
from ..models.document import DocumentChunk, KnowledgeGraph, GraphRelation
from ..core.database import Base
import logging

logger = logging.getLogger(__name__)


class KnowledgeGraphService:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self.graph = nx.DiGraph()
        self._initialized = True
        logger.info("KnowledgeGraphService initialized")
    
    def extract_entities(self, text: str, chunk_id: str) -> List[Dict]:
        """Extract entities from text using pattern matching"""
        entities = []
        
        # Extract regulations and acts
        regulation_patterns = [
            r'(RBI\s+Act|Banking\s+Regulation\s+Act|Reserve\s+Bank\s+of\s+India\s+Act)',
            r'(CICRA|Credit\s+Information\s+Companies\s+\(Regulation\)\s+Act)',
            r'(SARFAESI|Securitisation\s+and\s+Reconstruction\s+of\s+Financial\s+Assets\s+and\s+Enforcement\s+of\s+Security\s+Interest\s+Act)',
            r'(RBI\s+Master\s+Direction|RBI\s+Circular|RBI\s+Guidelines)',
        ]
        
        for pattern in regulation_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'type': 'regulation',
                    'name': match.group(1),
                    'value': None,
                    'chunk_id': chunk_id
                })
        
        # Extract monetary amounts
        amount_patterns = [
            r'₹[\d,]+(?:\.\d{2})?',
            r'[\d,]+(?:\.\d{2})?\s*(?:rupees|Rs\.|crore|lakh|million|billion)',
            r'[\d,]+(?:\.\d{2})?\s*%?\s*(?:of\s+.*?(?:capital|assets|loans|turnover))'
        ]
        
        for pattern in amount_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'type': 'amount',
                    'name': 'monetary_amount',
                    'value': match.group(0),
                    'chunk_id': chunk_id
                })
        
        # Extract dates and time periods
        date_patterns = [
            r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}',
            r'\d{2,4}[-/]\d{1,2}[-/]\d{1,2}',
            r'(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',
            r'\d+\s*(?:days|months|years|weeks)',
            r'within\s+\d+\s*(?:days|months|years)',
            r'not\s+later\s+than\s+\d+\s*(?:days|months|years)'
        ]
        
        for pattern in date_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'type': 'date',
                    'name': 'temporal_reference',
                    'value': match.group(0),
                    'chunk_id': chunk_id
                })
        
        # Extract banks and financial institutions
        bank_patterns = [
            r'(?:Scheduled\s+)?(?:Commercial\s+)?Bank',
            r'(?:Public\s+Sector\s+Bank|Private\s+Sector\s+Bank|Foreign\s+Bank)',
            r'(?:Cooperative\s+Bank|Regional\s+Rural\s+Bank)',
            r'(?:NBFC|Non-Banking\s+Financial\s+Company)',
            r'(?:CIC|Credit\s+Information\s+Company)',
        ]
        
        for pattern in bank_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'type': 'entity',
                    'name': match.group(0),
                    'value': None,
                    'chunk_id': chunk_id
                })
        
        # Extract regulatory concepts
        concept_patterns = [
            r'(?:Capital\s+Adequacy|CAR|Capital\s+to\s+Risk-Weighted\s+Assets\s+Ratio)',
            r'(?:Priority\s+Sector\s+Lending|PSL)',
            r'(?:Statutory\s+Liquidity\s+Ratio|SLR)',
            r'(?:Cash\s+Reserve\s+Ratio|CRR)',
            r'(?:Repo\s+Rate|Reverse\s+Repo\s+Rate)',
            r'(?:Base\s+Rate|Marginal\s+Cost\s+of\s+Funds\s+based\s+Lending\s+Rate|MCLR)',
            r'(?:KYC|Know\s+Your\s+Customer)',
            r'(?:AML|Anti-Money\s+Laundering)',
            r'(?:NPA|Non-Performing\s+Assets)',
            r'(?:Provisioning\s+Coverage\s+Ratio|PCR)',
        ]
        
        for pattern in concept_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'type': 'concept',
                    'name': match.group(0),
                    'value': None,
                    'chunk_id': chunk_id
                })
        
        # Extract compliance requirements
        compliance_patterns = [
            r'(?:shall\s+|must\s+|required\s+to|mandatory|compulsory)',
            r'(?:not\s+exceed|shall\s+not\s+exceed|maximum\s+limit)',
            r'(?:minimum\s+|at\s+least|not\s+less\s+than)',
            r'(?:within\s+\d+\s*(?:days|months|years)|not\s+later\s+than)',
            r'(?:submit\s+|file\s+|report\s+|disclose\s+)',
        ]
        
        for pattern in compliance_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                entities.append({
                    'type': 'requirement',
                    'name': 'compliance_requirement',
                    'value': match.group(0),
                    'chunk_id': chunk_id
                })
        
        return entities
    
    def extract_relations(self, text: str, entities: List[Dict]) -> List[Dict]:
        """Extract relationships between entities"""
        relations = []
        
        # Create entity index for easy lookup
        entity_text_map = {}
        for entity in entities:
            entity_text_map[entity['name']] = entity
        
        # Find regulatory relationships
        relation_patterns = [
            # Regulation regulates entity
            (r'({})\s+(?:regulates|governs|applies\s+to|covers)\s+({})'.format(
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'regulation']),
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'entity'])
            ), 'regulates'),
            
            # Entity must comply with regulation
            (r'({})\s+(?:must\s+comply\s+with|shall\s+adhere\s+to|is\s+subject\s+to)\s+({})'.format(
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'entity']),
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'regulation'])
            ), 'subject_to'),
            
            # Regulation defines concept
            (r'({})\s+(?:defines|specifies|lays\s+down)\s+({})'.format(
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'regulation']),
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'concept'])
            ), 'defines'),
            
            # Amount/Date requirement for entity
            (r'({})\s+(?:shall|must)\s+(?:not\s+exceed|be\s+at\s+least|maintain)\s+({})'.format(
                '|'.join([re.escape(e['name']) for e in entities if e['type'] == 'entity']),
                '|'.join([re.escape(e['name']) for e in entities if e['type'] in ['amount', 'date']])
            ), 'has_requirement'),
        ]
        
        for pattern, relation_type in relation_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                source_name = match.group(1)
                target_name = match.group(2)
                
                if source_name in entity_text_map and target_name in entity_text_map:
                    relations.append({
                        'source_entity': entity_text_map[source_name],
                        'target_entity': entity_text_map[target_name],
                        'relation_type': relation_type,
                        'weight': 1.0
                    })
        
        return relations
    
    def process_chunk(self, db: Session, chunk: DocumentChunk) -> None:
        """Process a single chunk to extract entities and relations"""
        try:
            # Extract entities
            entities = self.extract_entities(chunk.text, str(chunk.id))
            
            # Store entities in database
            entity_records = {}
            for entity in entities:
                kg_entity = KnowledgeGraph(
                    entity_type=entity['type'],
                    entity_name=entity['name'],
                    entity_value=entity['value'],
                    chunk_id=chunk.id,
                    graph_metadata={'source_text': chunk.text[:500]}  # Store snippet for context
                )
                db.add(kg_entity)
                db.flush()  # Get the ID
                entity_records[entity['name']] = kg_entity
            
            # Extract relations
            relations = self.extract_relations(chunk.text, entities)
            
            # Store relations in database
            for relation in relations:
                source_entity = entity_records.get(relation['source_entity']['name'])
                target_entity = entity_records.get(relation['target_entity']['name'])
                
                if source_entity and target_entity:
                    graph_relation = GraphRelation(
                        source_entity_id=source_entity.id,
                        target_entity_id=target_entity.id,
                        relation_type=relation['relation_type'],
                        weight=relation['weight'],
                        chunk_id=chunk.id
                    )
                    db.add(graph_relation)
            
            logger.info(f"Processed chunk {chunk.id}: {len(entities)} entities, {len(relations)} relations")
            
        except Exception as e:
            logger.error(f"Error processing chunk {chunk.id}: {str(e)}")
    
    def build_graph_from_db(self, db: Session) -> nx.DiGraph:
        """Build NetworkX graph from database entities and relations"""
        try:
            # Clear existing graph
            self.graph.clear()
            
            # Get all entities
            entities = db.query(KnowledgeGraph).all()
            
            # Add nodes
            for entity in entities:
                self.graph.add_node(
                    str(entity.id),
                    name=entity.entity_name,
                    type=entity.entity_type,
                    value=entity.entity_value,
                    chunk_id=str(entity.chunk_id)
                )
            
            # Get all relations
            relations = db.query(GraphRelation).all()
            
            # Add edges
            for relation in relations:
                self.graph.add_edge(
                    str(relation.source_entity_id),
                    str(relation.target_entity_id),
                    relation_type=relation.relation_type,
                    weight=relation.weight,
                    chunk_id=str(relation.chunk_id)
                )
            
            logger.info(f"Built graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
            return self.graph
            
        except Exception as e:
            logger.error(f"Error building graph from database: {str(e)}")
            return nx.DiGraph()
    
    def get_graph_data(self, db: Session, entity_types: Optional[List[str]] = None) -> Dict:
        """Get graph data in format suitable for visualization"""
        try:
            graph = self.build_graph_from_db(db)
            
            nodes = []
            edges = []
            
            # Filter nodes by type if specified
            for node_id, node_data in graph.nodes(data=True):
                if entity_types is None or node_data.get('type') in entity_types:
                    nodes.append({
                        'id': node_id,
                        'name': node_data.get('name', ''),
                        'type': node_data.get('type', ''),
                        'value': node_data.get('value', ''),
                        'chunk_id': node_data.get('chunk_id', '')
                    })
            
            # Add edges (only between filtered nodes)
            node_ids = {node['id'] for node in nodes}
            for source, target, edge_data in graph.edges(data=True):
                if source in node_ids and target in node_ids:
                    edges.append({
                        'source': source,
                        'target': target,
                        'relation_type': edge_data.get('relation_type', ''),
                        'weight': edge_data.get('weight', 1.0),
                        'chunk_id': edge_data.get('chunk_id', '')
                    })
            
            return {
                'nodes': nodes,
                'edges': edges,
                'stats': {
                    'total_nodes': graph.number_of_nodes(),
                    'total_edges': graph.number_of_edges(),
                    'filtered_nodes': len(nodes),
                    'filtered_edges': len(edges)
                }
            }
            
        except Exception as e:
            logger.error(f"Error getting graph data: {str(e)}")
            return {'nodes': [], 'edges': [], 'stats': {'total_nodes': 0, 'total_edges': 0, 'filtered_nodes': 0, 'filtered_edges': 0}}
    
    def get_entity_neighbors(self, db: Session, entity_id: str, depth: int = 2) -> Dict:
        """Get neighbors of an entity in the graph"""
        try:
            graph = self.build_graph_from_db(db)
            
            if entity_id not in graph:
                return {'nodes': [], 'edges': []}
            
            # Get subgraph around the entity
            nodes = set([entity_id])
            edges_to_include = set()
            
            for _ in range(depth):
                new_nodes = set()
                for node in nodes:
                    for neighbor in graph.neighbors(node):
                        new_nodes.add(neighbor)
                        edges_to_include.add((node, neighbor))
                    for predecessor in graph.predecessors(node):
                        new_nodes.add(predecessor)
                        edges_to_include.add((predecessor, node))
                
                nodes.update(new_nodes)
            
            # Build result
            result_nodes = []
            result_edges = []
            
            for node_id in nodes:
                node_data = graph.nodes[node_id]
                result_nodes.append({
                    'id': node_id,
                    'name': node_data.get('name', ''),
                    'type': node_data.get('type', ''),
                    'value': node_data.get('value', ''),
                    'chunk_id': node_data.get('chunk_id', '')
                })
            
            for source, target in edges_to_include:
                edge_data = graph[source][target]
                result_edges.append({
                    'source': source,
                    'target': target,
                    'relation_type': edge_data.get('relation_type', ''),
                    'weight': edge_data.get('weight', 1.0),
                    'chunk_id': edge_data.get('chunk_id', '')
                })
            
            return {'nodes': result_nodes, 'edges': result_edges}
            
        except Exception as e:
            logger.error(f"Error getting entity neighbors: {str(e)}")
            return {'nodes': [], 'edges': []}
    
    def search_entities(self, db: Session, query: str, entity_types: Optional[List[str]] = None) -> List[Dict]:
        """Search for entities by name"""
        try:
            query_obj = db.query(KnowledgeGraph).filter(
                KnowledgeGraph.entity_name.ilike(f'%{query}%')
            )
            
            if entity_types:
                query_obj = query_obj.filter(KnowledgeGraph.entity_type.in_(entity_types))
            
            entities = query_obj.limit(50).all()
            
            return [
                {
                    'id': str(entity.id),
                    'name': entity.entity_name,
                    'type': entity.entity_type,
                    'value': entity.entity_value,
                    'chunk_id': str(entity.chunk_id)
                }
                for entity in entities
            ]
            
        except Exception as e:
            logger.error(f"Error searching entities: {str(e)}")
            return []


# Singleton instance
knowledge_graph_service = KnowledgeGraphService()
