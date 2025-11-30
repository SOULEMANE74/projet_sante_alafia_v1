# simulateur_lits.py
import sqlite3
import time
import random
import datetime

def update_beds():
    while True:
        conn = sqlite3.connect('urgences.db')
        c = conn.cursor()
        
        # On met à jour chaque hôpital
        c.execute("SELECT id, hopital_nom, lits_total FROM lits_urgence")
        hopitaux = c.fetchall()
        
        print(f"\n--- MISE À JOUR ({datetime.datetime.now().strftime('%H:%M:%S')}) ---")
        for h_id, nom, total in hopitaux:
            # Simulation : nombre de lits dispos change (entre 0 et le max)
            # On force parfois 0 pour simuler la saturation
            nouveaux_dispo = random.choice([0, 0, random.randint(1, total // 2)])
            
            c.execute("""
                UPDATE lits_urgence 
                SET lits_disponibles = ?, last_updated = ? 
                WHERE id = ?
            """, (nouveaux_dispo, datetime.datetime.now(), h_id))
            
            status = "COMPLET" if nouveaux_dispo == 0 else f" {nouveaux_dispo} lits"
            print(f"{nom} : {status}")

        conn.commit()
        conn.close()
        
        # Pause de 10 secondes
        time.sleep(30)

if __name__ == "__main__":

    update_beds()