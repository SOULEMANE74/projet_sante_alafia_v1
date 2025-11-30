# Projet Alafia sante
...existing code...
# Projet Alafia sante

**Résumé**

Alafia Assistant est un assistant RAG (Retrieval-Augmented Generation) médical: hybridation Dense (embeddings + FAISS/Chroma) et Sparse (BM25), avec génération via LLM local (Ollama) ou mode *embedding-only* (all‑MiniLM‑L6‑v2) pour extraire des passages sans appel réseau.

Principales fonctionnalités

- Indexation et recherche hybride (Dense + BM25)
- Fusion des résultats par Reciprocal Rank Fusion (RRF)
- Pipeline RAG : retrieve → construire contexte → génération LLM (ou fallback extractif)
- Interface Streamlit : `app.py`

Prérequis

- Windows 10/11
- Python 3.10+
- Ollama (optionnel, pour LLM local) ou clé API pour un LLM distant (ex : GROQ)

Installation (PowerShell)

1. Cloner le dépôt.
2. Créer et activer un environnement virtuel (recommandé) :
   ```
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Installer les dépendances :
   ```
   pip install -r requirements.txt
   ```

Configuration (.env)

- Créer un fichier `.env` à la racine (même dossier que `app.py`) :
  ```
  GROQ_API_KEY=sk_xxx_your_key_here
  ```

Lancer l'application Streamlit

- Depuis la racine du projet :
  ```
  streamlit run app.py
  ```

Scripts et utilitaires

- `build_agent.py` : agent avec outils spécialisés (RAG, vérif lits)
- `step_2/buid_hospitals_knowledge.py` : script de construction de la connaissance (PDF → chunks → embeddings → index)
- `modules/` : code modulaire (retriever.py, embedding.py, vectorStore.py, RAG.py, ...)

Fichiers de cache / index importants

- `faiss_store/` : index FAISS
- `faiss_store/bm25_chunks.pkl` : cache BM25 (chargement rapide des chunks)
- `data_source/vector_store/` : ChromaDB persistant (si utilisé)

Mode "embedding-only" (all‑MiniLM‑L6‑v2)

- Pour utiliser all‑MiniLM uniquement pour retrieval (sans génération LLM), instancier la pipeline avec `llm_model="all-MiniLM-L6-v2"`. La pipeline renverra des extraits des meilleurs documents au lieu d'appels réseau.

Dépannage rapide

- WinError 10061 (connection refused)
  - Vérifier si Ollama est lancé et écoute le port (par défaut 11434) :
    ```
    Test-NetConnection -ComputerName localhost -Port 11434
    ```
  - Lister les modèles Ollama :
    ```
    ollama list
    ```
  - Si modèle manquant :
    ```
    ollama pull <model>
    ```

- Variable d'environnement absente
  - Vérifier que `.env` est chargé (`load_dotenv()`) et que vous exécutez le script dans le même terminal :
    ```
    echo $env:GROQ_API_KEY
    ```
  - Pour Streamlit, utilisez `.streamlit/secrets.toml` ou chargez `.env` avant l'initialisation.

- `ModuleNotFoundError: No module named 'modules'`
  - Exécuter le script depuis la racine du projet ou ajouter au début des scripts :
    ```python
    import os, sys
    ROOT = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, ROOT)
    ```

Bonnes pratiques

- Utiliser le même EmbeddingManager pour indexer et rechercher (même modèle).
- Ne commiter jamais de clés API dans le dépôt.
- Sauvegarder les index avant d'expérimenter (copie du dossier `faiss_store/` et `vector_store/`).
- Ajouter `__init__.py` dans `modules/` pour garantir l'import comme package.

Structure proposée (résumé)

- `app.py` — UI Streamlit  
- `build_agent.py` — agent orchestration  
- `step_2/` — scripts de construction d'index  
- `modules/`  
  - `embedding.py`  
  - `retriever.py`  
  - `vectorStore.py`  
  - `RAG.py`  
- `faiss_store/`, `data_source/` — index et données

# Fin du fichier (avec newline)