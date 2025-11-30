import streamlit as st
import os
import sqlite3
import time
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from modules.vectorStore import FaissVectorStore
from modules.embedding import EmbeddingPipeline
from langchain_core.messages import AIMessage, HumanMessage

# --- CONFIGURATION DE LA PAGE ---
st.set_page_config(
    page_title="SAMU Alafia - Régulation",
    layout="wide"
)

# --- CSS POUR LE STYLE "URGENCE" ---
st.markdown("""
<style>
    .stChatMessage { border-radius: 10px; padding: 10px; }
    .stStatus { font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# --- 1. DÉFINITION DES OUTILS (Copiés de agent_hybride.py) ---
@tool
def consult_hospital_services(query: str):
    """Savoir quel hôpital traite une pathologie (RAG)."""
    try:
        emb = EmbeddingPipeline()
        vs = FaissVectorStore(persist_dir="faiss_hopitaux") 
        if not vs.load(): return "Erreur Base."
        q_emb = emb.embed_chunks([type('obj', (object,), {'page_content': query})])[0]
        results = vs.search(q_emb, top_k=1) # Top 1 pour économiser les tokens
        if not results: return "Pas d'info."
        return f"Info Services : {results[0]['content'][:800]}" # Coupe à 800 chars
    except Exception as e:
        return f"Erreur RAG : {e}"

@tool
def check_beds_availability(quartier: str = None):
    """Vérifier les lits dispos en temps réel (SQL)."""
    try:
        conn = sqlite3.connect('urgences.db')
        c = conn.cursor()
        c.execute("SELECT hopital_nom, lits_disponibles, quartier FROM lits_urgence WHERE lits_disponibles > 0")
        results = c.fetchall()
        conn.close()
        if not results: return "ALERTE: TOUT EST COMPLET."
        txt = "Lits Dispos :\n"
        for nom, lits, loc in results:
            txt += f"- {nom} ({loc}) : {lits} places\n"
        return txt
    except Exception as e:
        return f"Erreur SQL : {e}"

# --- 2. FONCTION DE CHARGEMENT DE L'AGENT ---
@st.cache_resource
def load_agent():
    # Clé API (Assure-toi qu'elle est dans .streamlit/secrets.toml ou ici)
    api_key = os.environ.get("GROQ_API_KEY") 
    # Si pas de variable d'env, on peut la mettre ici pour tester (déconseillé en prod)
    # api_key = "gsk_..." 
    
    if not api_key:
        return None, "Clé API manquante"

    llm = ChatGroq(
        model="llama-3.1-8b-instant", # Modèle recommandé
        temperature=0,
        api_key=api_key
    )
    
    tools = [consult_hospital_services, check_beds_availability]
    
    prompt = """Tu es le Régulateur SAMU du Togo. 
RÈGLES :
1. Identifie le besoin médical via 'consult_hospital_services'.
2. Vérifie la place via 'check_beds_availability'.
3. Croise les infos et donne UNE recommandation précise.
4. Sois concis."""
    
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=prompt  # String only
    )

    return agent, "OK"

# --- 3. INTERFACE UTILISATEUR ---

# Sidebar : État des urgences en direct
with st.sidebar:
    st.title("Monitor Urgences ")
    st.markdown("---")
    
    if st.button(" Actualiser les Lits"):
        st.rerun()

    # Petit tableau de bord SQL
    try:
        conn = sqlite3.connect('urgences.db')
        import pandas as pd
        df = pd.read_sql_query("SELECT hopital_nom, lits_disponibles as Lits FROM lits_urgence", conn)
        conn.close()
        st.dataframe(df, hide_index=True)
    except:
        st.error("DB introuvable")

# Zone Chat
st.title("SAMU Alafia - Assistant de Triage")
st.caption("Assistant IA Hybride (RAG + SQL Temps Réel)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Affichage Historique
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"): st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"): st.markdown(msg.content)

# Chargement Agent
agent_executor, status = load_agent()

if not agent_executor:
    st.error(f"Erreur Agent : {status}")
    st.stop()

# Interaction
if user_input := st.chat_input("Décrivez l'urgence (ex: Accident moto à Bè, femme enceinte...)"):
    # 1. Affiche User
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append(HumanMessage(content=user_input))
    
    # 2. Réponse Agent
    with st.chat_message("assistant"):
        with st.status("Analyse en cours...", expanded=True) as status_box:
            st.write("echerche protocoles médicaux...")
            st.write("Vérification disponibilités lits...")
            
            # Appel Agent
            try:
                # 
                response_text = ""
                placeholder = st.empty()
                
                for chunk in agent_executor.stream({
                    "messages": [{"role": "user", "content": user_input}]
                }, stream_mode="values"):
                    # Extract the latest message from the stream
                    latest_msg = chunk["messages"][-1]
                    if hasattr(latest_msg, 'content') and latest_msg.content:
                        response_text = latest_msg.content
                        placeholder.markdown(response_text)
                
                status_box.update(label="Solution trouvée", state="complete", expanded=False)
                st.session_state.messages.append(AIMessage(content=response_text))
                
            except Exception as e:
                st.error(f"Erreur technique : {e}")