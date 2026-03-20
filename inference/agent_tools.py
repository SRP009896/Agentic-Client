import json
import os
import pickle
import numpy as np
import faiss
import torch
import jieba
from typing import List, Dict, Any, Tuple
from transformers import AutoModel, AutoTokenizer
from rank_bm25 import BM25Okapi

# We import the LLM generator for rewrite and filter
from utils import generate_response

# Configuration
# EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
EMBEDDING_MODEL_NAME = '/data/cf-model-gps-share/sunrp/pretrain_model/Qwen3-Embedding-0___6B/'

class EmbeddingModel:
    """Wrapper for embedding model using Transformers."""
    def __init__(self, model_name=EMBEDDING_MODEL_NAME):
        print(f"Loading Query Encoder: {model_name}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
            self.model.eval()
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
        except Exception as e:
            print(f"Error loading model {model_name}: {e}")
            raise e
                
    def encode(self, texts: List[str], batch_size=32) -> np.ndarray:
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                last_hidden_state = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
                sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                embeddings = sum_embeddings / sum_mask
                
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.append(embeddings.cpu().numpy())
                
        return np.vstack(all_embeddings)

class PersonalMemoryRetrieval:
    """
    Handles 'lookup_profile' using Hybrid Search (FAISS + BM25) + LLM Rewrite/Filter.
    """
    def __init__(self, texts: List[str], embeddings: np.ndarray, embedder: EmbeddingModel):
        self.embedder = embedder
        self.texts = texts
        self.index = None
        self.bm25 = None
        
        if self.texts and len(self.texts) > 0:
            self._build_indexes(embeddings)

    def _build_indexes(self, embeddings):
        # 1. FAISS
        if embeddings is not None and len(embeddings) > 0:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.index.add(embeddings)
            
        # 2. BM25 (built on the fly since corpus is small per user)
        tokenized_corpus = [list(jieba.cut(text)) for text in self.texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
    def _rewrite_query(self, raw_query: str) -> List[str]:
        prompt = f"""# Role
你是一个智能查询重写器。用户的输入可能是不规范的、包含多跳逻辑的或者是口语化的。
你需要将其改写成包含 2 个独立且具体的检索关键词短语（用于向量和BM25检索）。

# Input Raw Query
"{raw_query}"

# Output
请分行输出重写后的短句，每行要求：
- 提取最核心的实体和意图
- 去除多余的助词和语气词
- 只输出纯文本行，不要前缀标号。例子：
用户当前欠款总额
最近一次通话的还款承诺
"""
        try:
            res = generate_response(prompt, temperature=0.3).strip()
            queries = [q.strip() for q in res.split('\\n') if q.strip()]
            queries = [q for q in queries if len(q) > 1]
            if not queries:
                return [raw_query]
            return queries[:2]  # Keep it constrained
        except Exception:
            return [raw_query]
            
    def _filter_with_llm(self, raw_query: str, candidates: List[str]) -> str:
        candidates_str = "\\n".join([f"- {c}" for c in candidates])
        prompt = f"""# Role
你是一个信息提取器。你的任务是从一组杂乱的记忆片段召回结果中，提取出真正能回答用户 Query 的信息。

# Original Query
"{raw_query}"

# Recalled Memory Candidates
{candidates_str}

# Task
阅读上面的记忆候选集：
1. 如果里面有相关信息能回答 Query，请将其综合成一段连贯且精准的回答返回（不要复述没有用到的信息）。
2. 如果没有任何片段能回答或与 Query 相关，请仅仅输出："未找到相关信息。"

# Output
只输出最终的提取结果。"""
        try:
            return generate_response(prompt, temperature=0.1).strip()
        except Exception:
            return "\\n".join(candidates[:3]) # fallback to raw top 3
            
    def search(self, raw_query: str, top_k: int = 5) -> str:
        if self.index is None or self.index.ntotal == 0 or not self.texts:
            return "No information found."
            
        # 1. Query Rewrite
        expanded_queries = self._rewrite_query(raw_query)
        expanded_queries.append(raw_query) # Always include original
        
        # We will use Dict to track max score per document
        all_candidates_scores = {} # text -> score
        
        for q in expanded_queries:
            # Dense Search
            q_vec = self.embedder.encode([q])
            D, I = self.index.search(q_vec, top_k)
            for score, idx in zip(D[0], I[0]):
                if idx != -1 and score > 0.3:
                    text = self.texts[idx]
                    all_candidates_scores[text] = max(all_candidates_scores.get(text, 0), score)
                    
            # Sparse Search (BM25)
            tokenized_q = list(jieba.cut(q))
            bm25_scores = self.bm25.get_scores(tokenized_q)
            top_bm25_idx = np.argsort(bm25_scores)[::-1][:top_k]
            for idx in top_bm25_idx:
                score = bm25_scores[idx]
                if score > 1.0: # threshold
                    text = self.texts[idx]
                    # We slightly normalize BM25 score to mix with cosine, tough practically RRF is better.
                    # Here we just use a simplified scoring accumulation for the sake of speed.
                    all_candidates_scores[text] = all_candidates_scores.get(text, 0) + (score * 0.1)

        # Sort and take top_k overall
        sorted_candidates = sorted(all_candidates_scores.items(), key=lambda x: x[1], reverse=True)
        top_candidates = [k for k, v in sorted_candidates[:top_k]]
        
        if not top_candidates:
            return "No relevant information found in profile."
            
        # 3. LLM Filter / Rerank
        final_answer = self._filter_with_llm(raw_query, top_candidates)
        return final_answer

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
                    self.pkg = PersonalMemoryRetrieval(
                        case_data.get('texts', []), # We use texts instead of triples now
                        case_data['embeddings'], 
                        self.embedder
                    )
                else:
                    print(f"Case {case_no}-{record_no} not found in Memory DB.")
                    self.pkg = PersonalMemoryRetrieval([], None, self.embedder)
        else:
            print("Memory DB file not found.")
            self.pkg = PersonalMemoryRetrieval([], None, self.embedder)

    def lookup_profile(self, query: str) -> str:
        if self.pkg:
            return self.pkg.search(query)
        return "Profile not loaded."
        
    def check_policy(self, query: str) -> str:
        return self.policy_kb.search(query)
