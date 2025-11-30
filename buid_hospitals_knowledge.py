# build_hospital_knowledge.py
import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from modules.vectorStore import FaissVectorStore
from modules.embedding import EmbeddingPipeline

# Configuration
PDF_PATH = "data_hospitals/fiche identité.pdf"
PERSIST_DIR = "faiss_hopitaux" # Dossier où sera stockée la mémoire des hôpitaux

def build_knowledge():
    print(f"[BUILD] Chargement du fichier : {PDF_PATH}...")
    
    if not os.path.exists(PDF_PATH):
        print(f"[ERREUR] Le fichier {PDF_PATH} est introuvable.")
        return

    # 1. Chargement du PDF
    loader = PyMuPDFLoader(PDF_PATH)
    raw_docs = loader.load()
    print(f"[INFO] {len(raw_docs)} pages chargées.")

    # 2. Découpage (Chunking)
    # On utilise des chunks un peu plus gros pour garder le contexte des services ensemble
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "Hôpital", "Service"] # Séparateurs intelligents
    )
    chunks = text_splitter.split_documents(raw_docs)
    print(f"[INFO] Découpé en {len(chunks)} fragments.")

    # 3. Vectorisation et Sauvegarde
    emb_manager = EmbeddingPipeline()
    vector_store = FaissVectorStore(persist_dir=PERSIST_DIR)
    
    embeddings = emb_manager.embed_chunks(chunks)
    metadatas = [c.metadata for c in chunks]
    
    # Ajout du texte dans les métadonnées (crucial pour le RAG)
    for i, meta in enumerate(metadatas):
        meta["text"] = chunks[i].page_content
        meta["source"] = "Fiche Identité Hôpitaux"

    vector_store.add_embeddings(embeddings, metadatas)
    vector_store.save()
    
    print(f"[SUCCÈS] Base de connaissance Hôpitaux construite dans '{PERSIST_DIR}' !")

if __name__ == "__main__":
    build_knowledge()