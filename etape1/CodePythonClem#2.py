# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
IRECTIONS = {
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
    64: (-1, 0),
    128: (-1, 1),
} 

def calculer_directions_ecoulement(mnt_corrige, resolution_x, resolution_y):
    nb_lignes, nb_colonnes = mnt_corrige.shape
    # Tableau de résultats, rempli de 0 au départ (0 = l'eau ne va nulle part)
    directions = np.zeros((nb_lignes, nb_colonnes), dtype=int)
    
    # On regarde chaque case du MNT une par une
    for ligne in range(nb_lignes):
        for colonne in range(nb_colonnes):
                altitude = mnt_corrige[ligne, colonne]
                meilleure_pente = 0 # on cherche la descente la plus forte
                
                # On teste les 8 voisins
                for code, (d_ligne, d_colonne) in DIRECTIONS.items():
                    voisin_ligne = ligne + d_ligne
                    voisin_colonne = colonne + d_colonne
                    
                    # On ignore les voisins qui sont en dehors du MNT
                    if voisin_ligne < 0 or voisin_ligne >= nb_lignes:
                        continue
                    if voisin_colonne < 0 or voisin_colonne >= nb_colonnes:
                        continue
                   
                    # Distance réelle entre les deux cases (Pythagore), en mètres
                    distance = np.sqrt((d_ligne * resolution_y) ** 2 + (d_colonne * resolution_x) ** 2)
                    # Pente = (différence d'altitude) / distance
                    pente = (altitude - mnt_corrige[voisin_ligne, voisin_colonne]) / distance
                    # Si ce voisin est plus bas que tous les précédents, on le garde
                    if pente > meilleure_pente:
                        meilleure_pente = pente
                        directions[ligne, colonne] = code
    return directions
 
    
 
def calculer_aire_drainee(directions_ecoulement, aire_maille):
    """Calcule l'aire drainée cumulée en chaque maille à partir des directions
    d'écoulement. L'aire d'une maille est en mètres carrés (m^2) et la grille
    résultante est en mètres carrés (m^2)."""
    nb_lignes, nb_colonnes = directions_ecoulement.shape
    aire = np.full((nb_lignes, nb_colonnes), aire_maille, dtype=float)

    for ligne in range(nb_lignes):
        for colonne in range(nb_colonnes):
            l, c = ligne, colonne
            nb_pas = 0

            while directions_ecoulement[l, c] != 0 and nb_pas < nb_lignes * nb_colonnes:
                d_ligne, d_colonne = DIRECTIONS[directions_ecoulement[l, c]]
                l = l + d_ligne
                c = c + d_colonne
                nb_pas = nb_pas + 1

                if l < 0 or l >= nb_lignes or c < 0 or c >= nb_colonnes:
                    break

                aire[l, c] = aire[l, c] + aire_maille

    return aire


def calculer_pente(mnt_corrige, resolution_x, resolution_y):
    pente_y, pente_x = np.gradient(mnt_corrige, resolution_y, resolution_x)
    pente = np.sqrt(pente_x ** 2 + pente_y ** 2)
    return pente


def extraire_reseau_hydrographique(aire_drainee, seuil_aire_m2):
    reseau = (aire_drainee >= seuil_aire_m2).astype(int)
    return reseau

