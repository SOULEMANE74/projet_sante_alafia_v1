# setup_urgences.py
import sqlite3
import datetime

def init_db():
    # Cela va créer le fichier 'urgences.db' s'il n'existe pas 
    conn = sqlite3.connect('C:/Users/soulemane/Documents/projet_sante/urgences.db')
    c = conn.cursor()
    
    # Création de la table (C'est ici que l'erreur est corrigée)
    c.execute('''
        CREATE TABLE IF NOT EXISTS lits_urgence (
            id INTEGER PRIMARY KEY,
            hopital_nom TEXT,
            quartier TEXT,
            lits_total INTEGER,
            lits_disponibles INTEGER,
            specialite TEXT,
            last_updated TIMESTAMP
        )
    ''')
    
    # Données initiales (On remplit la table pour ne pas qu'elle soit vide)
    hopitaux = [
        ("CHU Sylvanus Olympio", "Tokoin", 50, 2, "Traumatologie", datetime.datetime.now()),
        ("CHU Campus", "Campus", 40, 5, "Pédiatrie", datetime.datetime.now()),
        ("Hôpital de Bè", "Bè", 30, 8, "Maternité", datetime.datetime.now()),
        ("Clinique Biasa", "Nyékonakpoé", 15, 5, "Cardiologie", datetime.datetime.now()),
        ("Polyclinique Saint-Joseph", "Hédzranawoé", 20, 10, "Urologie", datetime.datetime.now()),
        ("Hôpital de Dogta-Lafiè", "Agoè", 60, 12, "Imagerie", datetime.datetime.now()),
        ("CHU Kara", "Kara", 45, 4, "Général", datetime.datetime.now())
    ]
    
    # Nettoyage et insertion
    c.execute("DELETE FROM lits_urgence")
    c.executemany("INSERT INTO lits_urgence (hopital_nom, quartier, lits_total, lits_disponibles, specialite, last_updated) VALUES (?, ?, ?, ?, ?, ?)", hopitaux)
    
    conn.commit()
    conn.close()
    print("[OK] Base de données 'urgences.db' créée et initialisée !")

if __name__ == "__main__":
    init_db()