import streamlit as st
import os
import pickle
import time

# Import de tes modules existants
from modules.RAG import RAGPipeline
from modules.retriever import RAGRetriever
from modules.vectorStore import FaissVectorStore
from modules.embedding import EmbeddingPipeline

# Configuration de la page
st.set_page_config(
    page_title="Alafia Assistant",
    page_icon="🇹🇬",
    layout="wide"
)

# Constantes
BM25_PATH = "faiss_store/bm25_chunks.pkl"

# --- FONCTION DE CHARGEMENT (CACHÉE) ---
@st.cache_resource
def load_rag_engine():
    try:
        print("[INIT] Chargement des ressources IA...")
        
        # Récupération de la clé API 
        api_key = st.secrets.get("GROQ_API_KEY", os.environ.get("GROQ_API_KEY"))
    
        # embedding 
        emb_manager = EmbeddingPipeline()
        
        # Vector Store
        vector_store = FaissVectorStore()
        if not vector_store.load():
            return None, "Erreur: Index FAISS introuvable."

        # C. BM25
        if not os.path.exists(BM25_PATH):
            return None, "Erreur: Cache BM25 introuvable."
            
        with open(BM25_PATH, "rb") as f:
            chunks = pickle.load(f)

        # Init Pipeline avec GROQ
        retriever = RAGRetriever(vector_store, chunks, emb_manager)
        
        #  Clé API et choix du model
        rag_pipeline = RAGPipeline(
            retriever, 
            llm_model="llama-3.1-8b-instant", 
            api_key=api_key
        ) 
        
        return rag_pipeline, "OK"
        
    except Exception as e:
        return None, f"Erreur critique : {str(e)}"

# --- INTERFACE UTILISATEUR (SIDEBAR) ---
with st.sidebar:
    st.title("Alafia Assistant ")
    st.markdown("---")
    st.markdown("**Version:** xxxxxxxxxxxxx")
    st.markdown("**Modèle:** Mistral xxxxxxxxxx")
    st.markdown("**Mode:** RAG Hybride (Dense + Sparse)")
    
    st.markdown("---")
    if st.button("Effacer l'historique !!"):
        st.session_state.messages = []
        st.rerun()

    st.warning("**Avertissement :** Cet assistant est une IA !!")

# --- 3. CHARGEMENT DU MOTEUR ---
if "rag_engine" not in st.session_state:
    with st.spinner("Initialisation du Moteur médical d'Alafia... (Cela peut prendre 10-20s)"):
        engine, status = load_rag_engine()
        if engine:
            st.session_state.rag_engine = engine
            st.success("Système prêt !")
        else:
            st.error(status)
            st.stop()

# ---  GESTION DU CHATE ---

# Initialiser l'historique
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Bonjour ! Je suis Alafia, votre assistant d'orientation medical. Comment puis-je vous aider aujourd'hui ?"}
    ]

# Afficher les messages précédents
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Zone de saisie utilisateur
if prompt := st.chat_input("Posez votre question médicale ici..."):
    # 1. Afficher le message utilisateur
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Générer la réponse
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        with st.spinner("Analyse des protocoles médicaux en cours..."):
            # Appel au moteur RAG
            start_time = time.time()
            response = st.session_state.rag_engine.run(prompt)
            duration = time.time() - start_time
            
            answer_text = response["answer"]
            sources = response["sources"]
            confidence = response.get("confidence", 0.0)

            # Construction de l'affichage final
            full_response = f"{answer_text}\n\n"
            
            # Affichage progressif 
            message_placeholder.markdown(full_response)
            
            # Affichage des métadonnées 
            # with st.expander(f"Sources consultées ({len(sources)}) - {duration:.2f}s"):
            #     st.markdown(f"**Score de pertinence IA :** {confidence:.4f}")
            #     for src in sources:
            #         st.markdown(f"- {src}")

    # 3. Sauvegarder la réponse dans l'historique
    st.session_state.messages.append({"role": "assistant", "content": answer_text})
    