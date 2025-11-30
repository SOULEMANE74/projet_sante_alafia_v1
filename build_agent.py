# agent_hybride.py
import os
import sqlite3
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
# from langchain.agents import AgentExecutor
from langchain.agents import create_agent 
from langchain_core.prompts import ChatPromptTemplate
from modules.vectorStore import FaissVectorStore
from modules.embedding import EmbeddingPipeline

load_dotenv()


# --- 1. OUTIL RAG (Qualité des soins) ---
@tool
def consult_hospital_services(query: str):
    """
    Utilise cette fonction pour savoir quel hôpital est capable de traiter une pathologie spécifique.
    Exemple : "Qui traite les jambes cassées ?" ou "Où accoucher ?"
    Retourne les descriptions des hôpitaux pertinents.
    """
    try:
        # Chargement à la volée (ou globalement pour optimiser)
        emb = EmbeddingPipeline()
        # Attention : on charge le dossier spécifique créé à l'étape 1
        vs = FaissVectorStore(persist_dir="faiss_hopitaux") 
        if not vs.load():
            return "Erreur : Base de connaissance hôpitaux vide."
            
        # Recherche vecteur simple
        q_emb = emb.embed_chunks([type('obj', (object,), {'page_content': query})])[0]
        results = vs.search(q_emb, top_k=3)
        
        # Formatage pour le LLM
        context = "Information sur les capacités des hôpitaux :\n"
        for res in results:
            context += f"- {res['content']}\n"
        return context
    except Exception as e:
        return f"Erreur RAG : {e}"

# --- 2. OUTIL SQL (Disponibilité) ---
@tool
def check_beds_availability(quartier: str = None):
    """
    Utilise cette fonction pour vérifier le nombre de lits libres en temps réel.
    Ne donne PAS d'info sur les spécialités, juste sur la place physique.
    """
    conn = sqlite3.connect('urgences.db')
    c = conn.cursor()
    query = "SELECT hopital_nom, lits_disponibles, quartier FROM lits_urgence WHERE lits_disponibles > 0"
    c.execute(query)
    results = c.fetchall()
    conn.close()
    
    if not results:
        return "ALERTE : Tous les hôpitaux sont complets (0 lits)."
        
    txt = "Disponibilité actuelle des lits :\n"
    for nom, lits, loc in results:
        txt += f"- {nom} ({loc}) : {lits} places libres\n"
    return txt

# --- 3. LE CERVEAU DE L'AGENT ---
def run_agent():
    api_key = os.environ.get("GROQ_API_KEY")
    
    llm = ChatGroq(
        model="mixtral-8x7b-32768",
        temperature=0,
        api_key=api_key
    )
    
    tools = [consult_hospital_services, check_beds_availability]
    
    # Pass just the string, not ChatPromptTemplate
    system_prompt = """Tu es le Superviseur du SAMU Togo. Ta mission est vitale.
    
PROCÉDURE DE DÉCISION STRICTE :
1. ANALYSE MÉDICALE : Si l'utilisateur décrit un problème (ex: "accident", "accouchement"), utilise 'consult_hospital_services' pour identifier les hôpitaux compétents.
2. VÉRIFICATION LOGISTIQUE : Ensuite, utilise OBLIGATOIREMENT 'check_beds_availability' pour voir si ces hôpitaux ont de la place.
3. SYNTHÈSE : Croise les deux infos. Ne recommande JAMAIS un hôpital complet, même s'il est spécialisé. Ne recommande JAMAIS un hôpital incompétent, même s'il a de la place.

Si tout est complet ou inadapté, conseille le 112.
Sois bref, précis et rassurant."""
    
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt  # String only
    )
    
    print("AGENT SAMU HYBRIDE EN LIGNE...")
    
    while True:
        q = input("\nUrgence : ")
        if q.lower() == 'q': 
            break
        
        try:
            # Use "messages" key, not "input"
            result = agent.invoke({
                "messages": [{"role": "user", "content": q}]
            })
            print(result)
        except Exception as e:
            print(f"Erreur : {e}")

if __name__ == "__main__":
    run_agent()