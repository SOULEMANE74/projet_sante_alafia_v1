from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

class RAGRetriever:
    def __init__(self, vector_store, documents_chunks, embedding_manager, k_constant=60):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.k_constant = k_constant

        # BM25 (Sparse) 
        print("[INFO] Initialisation BM25...")
        self.bm25_retriever = BM25Retriever.from_documents(documents_chunks)
        self.bm25_retriever.k = 5

    def reciprocal_rank_fusion(self, dense_results, sparse_results):
        """Fusionne les résultats Dense et Sparse avec l'algo RRF"""
        doc_scores = {}
        
        def add_scores(results):
            for rank, doc in enumerate(results):
                # On utilise le contenu comme clé unique (attention aux doublons exacts)
                doc_id = doc.page_content
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {"doc": doc, "score": 0}
                doc_scores[doc_id]["score"] += 1.0 / (self.k_constant + rank)
        
        add_scores(dense_results)
        add_scores(sparse_results)
        
        # Tri décroissant
        sorted_docs = sorted(doc_scores.values(), key=lambda x: x["score"], reverse=True)
        return [item["doc"] for item in sorted_docs]

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0):
        print(f"[SEARCH] Query: '{query}'")

        # 1. Dense Retrieval (FAISS)
        # On génère l'embedding de la question
        q_emb = self.embedding_manager.embed_chunks([Document(page_content=query)])[0]
        
        # On interroge FAISS (CORRECTION CRITIQUE ICI)
        dense_raw = self.vector_store.search(q_emb, top_k=top_k)
        
        dense_docs = []
        for item in dense_raw:
            # On recrée un objet du type Document LangChain
            doc = Document(
                page_content=item["content"],
                metadata={**item["metadata"], "similarity_score": item["score"]}
            )
            dense_docs.append(doc)

        # 2. Sparse Retrieval (BM25)
        sparse_docs = self.bm25_retriever.invoke(query)

        # 3. Fusion
        fused_docs = self.reciprocal_rank_fusion(dense_docs, sparse_docs)
        
        # Filtrage optionnel (seulement sur les top résultats)
        return fused_docs[:top_k]