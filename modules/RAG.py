import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class RAGPipeline:
    def __init__(self, retriever, llm_model: str = "llama-3.1-8b-instant", api_key: str = None):
        self.retriever = retriever
        
       
        api_key = os.environ.get("GROQ_API_KEY")
    

        # 1. Initialisation du LLM Groq
        self.llm = ChatGroq(
            model=llm_model,
            temperature=0,
            api_key=api_key
        )
        
        # 2. Le Prompt Système 
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """Tu es un assistant médical  pour le grand lomé, nommé 'Alafia Assistant'.
            
            TES RÈGLES ABSOLUES :
            1. Utilise UNIQUEMENT le contexte fourni ci-dessous pour répondre.
            2. Si la réponse à la question n'est pas explicitement dans le contexte, TU DOIS RÉPONDRE EXACTEMENT : 
               "Je suis désolé, cette information ne figure pas dans mes protocoles. Je suis un assistant conçu uniquement pour vous aider sur le plan médical avec les documents validés dont je dispose."
            3. Si la question n'est pas d'ordre médical ou sort du cadre professionnel, réponds également la phrase ci-dessus.
            4. Ne jamais inventer de dosage ou de traitement.
            
            Contexte Médical :
            {context}"""),
            ("human", "{question}")
        ])
        
        self.chain = self.prompt_template | self.llm | StrOutputParser()

    def run(self, query: str, top_k: int = 5):
        print(f"[RAG] Traitement de la question : '{query}'")
        
        # Retrieval
        retrieved_docs = self.retriever.retrieve(query, top_k=top_k)
        
        # Si aucun document n'est trouvé (Score trop bas ou base vide)
        if not retrieved_docs:
            return {
                "answer": "Je suis désolé, cette information ne figure pas dans mes protocoles. Je suis un assistant conçu uniquement pour vous aider sur le plan médical avec les documents validés dont je dispose.",
                "sources": [],
                "confidence": 0.0
            }

        # Préparation du Contexte
        context_text = "\n\n---\n\n".join([d.page_content for d in retrieved_docs])
        
        # Génération
        try:
            answer = self.chain.invoke({
                "context": context_text,
                "question": query
            })
        except Exception as e:
            return {"answer": f"Erreur technique : {e}", "sources": [], "confidence": 0.0}

        # Sources
        sources = []
        for doc in retrieved_docs:
            src = doc.metadata.get("source", "Inconnue")
            page = doc.metadata.get("page", "?")
            sources.append(f"{src} (Page {page})")
        
        sources = list(set(sources))
        
        # Score de confiance basé sur le premier document
        confidence = retrieved_docs[0].metadata.get("similarity_score", 0.0) if retrieved_docs else 0.0

        return {
            "answer": answer,
            "sources": sources,
            "confidence": confidence,
            "context_used": context_text
        }