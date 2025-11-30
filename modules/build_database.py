# build_database.py
import os
import pickle
from embedding import EmbeddingPipeline
from vectorStore import FaissVectorStore
from documents_load import load_all_documents

# Chemins de sauvegarde
DATA_SOURCE = "./data_source"
BM25_STORE_PATH = "faiss_store/bm25_chunks.pkl"

def build():
    print("[BUILD] Démarrage de l'indexation...")
    
    # 1. Load & Chunk
    emb_manager = EmbeddingPipeline()
    raw_docs = load_all_documents(DATA_SOURCE)
    
    if not raw_docs:
        print("[ERROR] Pas de documents trouvés.")
        return

    chunks = emb_manager.chunk_documents(raw_docs)
    
    # 2. Vector Store (Dense)
    vector_store = FaissVectorStore()
    embeddings = emb_manager.embed_chunks(chunks)
    metadatas = [c.metadata for c in chunks]
    
    # On ajoute le texte dans les métadonnées pour FAISS
    for i, meta in enumerate(metadatas):
        meta["text"] = chunks[i].page_content

    vector_store.add_embeddings(embeddings, metadatas)
    vector_store.save()
    
    # 3. Sauvegarde des chunks pour BM25 (Sparse)
   
    print(f"[BUILD] Sauvegarde de {len(chunks)} chunks pour BM25...")
    with open(BM25_STORE_PATH, "wb") as f:
        pickle.dump(chunks, f)
        
    print("[BUILD] Terminé avec succès ")

if __name__ == "__main__":
    build()