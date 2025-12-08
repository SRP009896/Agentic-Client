import json
import os
import pickle
import networkx as nx
import numpy as np
import faiss
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer

# Configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "Qwen3-0.6B-embedding")

class EmbeddingModel:
    """Wrapper for embedding model."""
    def __init__(self, model_name=EMBEDDING_MODEL_NAME):
        print(f"Loading Query Encoder: {model_name}...")
        try:
            self.model = SentenceTransformer(model_name, trust_remote_code=True)
        except:
            print("Fallback to all-MiniLM-L6-v2")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
                
    def encode(self, texts: List[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

class PersonalKnowledgeGraph:
    """
    Handles 'lookup_profile' using NetworkX + FAISS.
    """
    def __init__(self, triples: List[List[str]], embeddings: np.ndarray, embedder: EmbeddingModel):
        self.graph = nx.MultiDiGraph()
        self.embedder = embedder
        self.triples = triples
        self.index = None
        
        self._build_graph()
        self._build_index(embeddings)

    def _build_graph(self):
        for triple in self.triples:
            if len(triple) == 3:
                s, p, o = triple
                self.graph.add_edge(s, o, relation=p)

    def _build_index(self, embeddings):
        if embeddings is not None and len(embeddings) > 0:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)
            
    def search(self, query: str, top_k: int = 3) -> str:
        if self.index is None or self.index.ntotal == 0:
            return "No information found."
            
        # 1. FAISS Search
        query_vec = self.embedder.encode([query])
        scores, indices = self.index.search(query_vec, top_k)
        
        hits = []
        hit_nodes = set()
        
        for i, idx in enumerate(indices[0]):
            if idx == -1 or scores[0][i] < 0.3: 
                continue
            triple = self.triples[idx]
            hits.append(triple)
            hit_nodes.add(triple[0])
            hit_nodes.add(triple[2])
            
        # 2. Subgraph Expansion
        expanded_hits = []
        for node in hit_nodes:
            if node in self.graph:
                for neighbor, edge_data in self.graph[node].items():
                    for k, attr in edge_data.items():
                        relation = attr.get('relation', 'related_to')
                        t = [node, relation, neighbor]
                        if t not in hits and t not in expanded_hits:
                            expanded_hits.append(t)
                            
        final_results = hits + expanded_hits[:2]
        
        if not final_results:
            return "No relevant information found in profile."
            
        return "\n".join([f"- {t[0]} {t[1]} {t[2]}" for t in final_results])

class PolicyKnowledgeBase:
    """
    Handles 'check_policy' using FAISS Strategy DB.
    """
    def __init__(self, base_dir: str, embedder: EmbeddingModel):
        self.strategies = []
        self.index = None
        self.embedder = embedder
        
        self._load_db(base_dir)
        
    def _load_db(self, base_dir):
        idx_path = os.path.join(base_dir, 'strategy.faiss')
        meta_path = os.path.join(base_dir, 'strategy_meta.pkl')
        
        if os.path.exists(idx_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(idx_path)
            with open(meta_path, 'rb') as f:
                self.strategies = pickle.load(f)
        else:
            print(f"Warning: Strategy DB not found in {base_dir}")
            
    def search(self, query: str, user_profile_summary: Dict[str, Any] = None, top_k: int = 1) -> str:
        if not self.strategies or self.index is None:
            return "No policies available."
            
        # 1. FAISS Search
        query_vec = self.embedder.encode([query])
        scores, indices = self.index.search(query_vec, 5) # Top 5 candidates
        
        candidates = []
        for i, idx in enumerate(indices[0]):
            if idx == -1: continue
            candidates.append({
                "strategy": self.strategies[idx],
                "score": scores[0][i]
            })
            
        if not candidates:
            return "No matching policy."

        # 2. Context Filtering (Placeholder)
        best_match = candidates[0]['strategy']
        
        return (f"Policy: {best_match.get('name')}\n"
                f"Action: {best_match.get('action')}\n"
                f"Template: {best_match.get('script_template')}")

class AgentTools:
    """
    Main interface.
    """
    def __init__(self, case_no: str = None, record_no: str = None):
        self.embedder = EmbeddingModel()
        
        # Load Global Strategy DB
        base_dir = os.path.join(os.path.dirname(__file__), 'data')
        self.policy_kb = PolicyKnowledgeBase(base_dir, self.embedder)
        
        # Load Case Memory
        self.pkg = None
        if case_no and record_no:
            self.load_case_memory(case_no, record_no)
            
    def load_case_memory(self, case_no: str, record_no: str):
        memory_db_path = os.path.join(os.path.dirname(__file__), 'data', 'memory_db.pkl')
        if os.path.exists(memory_db_path):
            with open(memory_db_path, 'rb') as f:
                all_memories = pickle.load(f)
                key = (str(case_no), str(record_no))
                case_data = all_memories.get(key)
                
                if case_data:
                    self.pkg = PersonalKnowledgeGraph(
                        case_data['triples'], 
                        case_data['embeddings'], 
                        self.embedder
                    )
                else:
                    print(f"Case {case_no}-{record_no} not found in Memory DB.")
                    self.pkg = PersonalKnowledgeGraph([], None, self.embedder)
        else:
            print("Memory DB file not found.")
            self.pkg = PersonalKnowledgeGraph([], None, self.embedder)

    def lookup_profile(self, query: str) -> str:
        if self.pkg:
            return self.pkg.search(query)
        return "Profile not loaded."
        
    def check_policy(self, query: str) -> str:
        return self.policy_kb.search(query)
