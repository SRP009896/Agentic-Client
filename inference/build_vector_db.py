import os
import json
import pickle
import numpy as np
import faiss
import sys
import torch
from transformers import AutoModel, AutoTokenizer

# Add parent directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils import get_output_path

# Config
MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct") # Default fallback if env not set
MEMORY_PATH = get_output_path("memory_snapshots_parquet1.jsonl")
STRATEGY_PATH = get_output_path("extracted_strategies_parquet1.jsonl")

class TransformerEmbedder:
    def __init__(self, model_name):
        print(f"Loading Model (Transformers): {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.model.eval()
        
        # Move to GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def encode(self, texts, batch_size=32, normalize_embeddings=True):
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            inputs = self.tokenizer(batch_texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Mean Pooling
                last_hidden_state = outputs.last_hidden_state
                attention_mask = inputs['attention_mask']
                
                input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
                sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                embeddings = sum_embeddings / sum_mask
                
                if normalize_embeddings:
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                    
                all_embeddings.append(embeddings.cpu().numpy())
                
        return np.vstack(all_embeddings)

    def get_sentence_embedding_dimension(self):
        return self.model.config.hidden_size

def main():
    # 1. Load Model
    embedder = TransformerEmbedder(MODEL_NAME)
    dim = embedder.get_sentence_embedding_dimension()
    
    base_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(base_dir, exist_ok=True)

    # 2. Build Strategy DB (Global -> FAISS)
<<<<<<< HEAD
    strat_path = get_output_path("extracted_strategies_test.jsonl")
=======
    strat_path = STRATEGY_PATH
>>>>>>> 25ead33fcf18c007d3f632586ca30298f17173e4
    print(f"Building Strategy Index from {strat_path}...")
    
    strategies = []
    if os.path.exists(strat_path):
        with open(strat_path, 'r', encoding='utf-8') as f:
            strategies = [json.loads(line) for line in f]
        
    if strategies:
        triggers = [s['trigger'] for s in strategies]
        embeddings = embedder.encode(triggers, normalize_embeddings=True)
        
        # Build FAISS Index
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        
        # Save
        faiss.write_index(index, os.path.join(base_dir, 'strategy.faiss'))
        with open(os.path.join(base_dir, 'strategy_meta.pkl'), 'wb') as f:
            pickle.dump(strategies, f)
    else:
        print("No strategies found, skipping Strategy DB build.")

    # 3. Build Memory DB (Case-Specific -> Dict of Embeddings)
<<<<<<< HEAD
    mem_path = get_output_path("memory_snapshots.jsonl")
=======
    mem_path = MEMORY_PATH
>>>>>>> 25ead33fcf18c007d3f632586ca30298f17173e4
    print(f"Building Memory DB from {mem_path}...")
    
    memory_data = {}
    if os.path.exists(mem_path):
        with open(mem_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    snap = json.loads(line)
                    if snap.get('turn_index') == 0:
                        key = (str(snap['case_no']), str(snap['record_no']))
                        triples = snap.get('memory_state', [])
                        
                        if triples:
                            texts = [f"{t[0]} {t[1]} {t[2]}" for t in triples]
                            emb = embedder.encode(texts, normalize_embeddings=True)
                            memory_data[key] = {
                                "triples": triples,
                                "embeddings": emb
                            }
                except:
                    continue
    
    with open(os.path.join(base_dir, 'memory_db.pkl'), 'wb') as f:
        pickle.dump(memory_data, f)
        
    print("Done.")

if __name__ == "__main__":
    main()
