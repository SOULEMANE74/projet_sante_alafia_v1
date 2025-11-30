import os
import faiss
import numpy as np
import pickle
from typing import List, Any

class FaissVectorStore:
    def __init__(self, persist_dir: str = "faiss_store", dim: int = 384):
        self.persist_dir = persist_dir
        self.index = None
        self.metadata = []  # Stockera tout: text, source, page...
        self.dim = dim
        
        # On ne charge PAS le modèle ici pour économiser la RAM
        # On suppose que les embeddings arrivent déjà calculés
        
    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any]):
        """Ajoute des vecteurs et leurs métadonnées"""
        if self.index is None:
            # IndexFlatL2 = Recherche Euclidienne (Mathématiquement proche du Cosinus si vecteurs normalisés)
            self.index = faiss.IndexFlatL2(self.dim)
        
        # FAISS attend du float32
        if embeddings.dtype != 'float32':
            embeddings = embeddings.astype('float32')
            
        self.index.add(embeddings)
        self.metadata.extend(metadatas)
        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")

    def save(self):
        os.makedirs(self.persist_dir, exist_ok=True)
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        
        if self.index:
            faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")

    def load(self):
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")
        
        if os.path.exists(faiss_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(faiss_path)
            with open(meta_path, "rb") as f:
                self.metadata = pickle.load(f)
            print(f"[INFO] Loaded Faiss index ({self.index.ntotal} vectors).")
            return True
        print("[WARN] No existing index found.")
        return False

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        """Retourne les documents avec leurs scores"""
        if not self.index:
            return []
            
        # Recherche vecteur
        D, I = self.index.search(query_embedding.reshape(1, -1).astype('float32'), top_k)
        
        results = []
        # I[0] contient les indices, D[0] les distances
        for idx, dist in zip(I[0], D[0]):
            if idx < len(self.metadata) and idx >= 0:
                meta = self.metadata[idx]
                # Conversion Distance L2 -> Score de similarité (approx)
                # Score = 1 / (1 + distance)
                similarity = 1 / (1 + dist)
                results.append({
                    "content": meta.get("text", ""),
                    "metadata": meta,
                    "score": similarity
                })
        return results