#Clemence
import io                         
from pathlib import Path         

import numpy as np               
import rasterio                    # pour lire/écrire les fichiers GeoTIFF (cartes)
import matplotlib.pyplot as plt    # pour dessiner les cartes
import topotoolbox as tt          
from rasterio.enums import Resampling   # pour lire le MNT en résolution réduite



# 2. HYDROLOGIE : DIRECTIONS D'ÉCOULEMENT, AIRE DRAINÉE, PENTE, RÉSEAU


# Les 8 directions possibles autour d'une case.
DIRECTIONS = {
    1: (0, 1),       # Est
    2: (1, 1),       # Sud-Est
    4: (1, 0),       # Sud
    8: (1, -1),      # Sud-Ouest
    16: (0, -1),     # Ouest
    32: (-1, -1),    # Nord-Ouest
    64: (-1, 0),     # Nord
    128: (-1, 1),    # Nord-Est
}


def calculer_directions_ecoulement(mnt_corrige, resolution_x, resolution_y):
    """Calcule les directions d'écoulement de surface à partir du MNT corrigé.
    Les résolutions sont en mètres (m) et les codes de direction renvoyés
    sont des entiers sans unité."""
   
    nb_lignes, nb_colonnes = mnt_corrige.shape

  
    directions = np.zeros((nb_lignes, nb_colonnes), dtype=int)

    for ligne in range(nb_lignes):
        
        for colonne in range(nb_colonnes):
            # Altitude de la case qu'on regarde (en mètres)
            altitude = mnt_corrige[ligne, colonne]
            # On cherche la descente la plus forte ; au départ, aucune (0)
            meilleure_pente = 0

            # On teste les 8 voisines (code = numéro de direction)
            for code, (d_ligne, d_colonne) in DIRECTIONS.items():
                # Position de la voisine = position de la case + déplacement
                voisin_ligne = ligne + d_ligne
                voisin_colonne = colonne + d_colonne

                # Si la voisine est au-dessus ou en dessous du MNT, on l'ignore
                if voisin_ligne < 0 or voisin_ligne >= nb_lignes:
                    continue  # "continue" = on passe directement à la voisine suivante
                # Si la voisine est à gauche ou à droite du MNT, on l'ignore aussi
                if voisin_colonne < 0 or voisin_colonne >= nb_colonnes:
                    continue

                # Distance réelle entre les deux cases, en mètres (théorème de Pythagore).
                # Une voisine en diagonale est plus loin qu'une voisine à côté.
                distance = np.sqrt((d_ligne * resolution_y) ** 2
                                   + (d_colonne * resolution_x) ** 2)

                # Pente vers cette voisine = différence d'altitude / distance.
                # Résultat positif = la voisine est plus basse (ça descend).
                pente = (altitude - mnt_corrige[voisin_ligne, voisin_colonne]) / distance

                # Si cette descente est plus forte que toutes les précédentes...
                if pente > meilleure_pente:
                    # ...on retient sa pente...
                    meilleure_pente = pente
                    # ...et on note son code dans la grille : l'eau ira par là
                    directions[ligne, colonne] = code

    # On renvoie la grille complète des directions
    return directions


def calculer_aire_drainee(directions_ecoulement, aire_maille):
    """Calcule l'aire drainée cumulée en chaque maille à partir des directions
    d'écoulement. L'aire d'une maille est en mètres carrés (m^2) et la grille
    résultante est en mètres carrés (m^2)."""
    # UTILITÉ : pour chaque case, calculer la surface totale qui lui envoie de l'eau.
    # Plus l'aire est grande, plus la case est probablement dans une rivière.

    # Nombre de lignes et de colonnes de la grille
    nb_lignes, nb_colonnes = directions_ecoulement.shape

    # Au départ, chaque case draine seulement sa propre surface (ex. 100 m²)
    aire = np.full((nb_lignes, nb_colonnes), aire_maille, dtype=float)

    # On prend chaque case comme point de départ d'une "goutte d'eau"
    for ligne in range(nb_lignes):
        for colonne in range(nb_colonnes):
            # Position actuelle de la goutte (au départ : la case de départ)
            l, c = ligne, colonne
            # Compteur de pas (sert de sécurité pour éviter une boucle infinie)
            nb_pas = 0

            # Tant que l'eau a une direction (code différent de 0) on la suit
            while directions_ecoulement[l, c] != 0 and nb_pas < nb_lignes * nb_colonnes:
                # On lit le déplacement correspondant au code de direction
                d_ligne, d_colonne = DIRECTIONS[directions_ecoulement[l, c]]
                # La goutte avance d'une case vers l'aval
                l = l + d_ligne
                c = c + d_colonne
                # On compte ce pas
                nb_pas = nb_pas + 1

                # Si la goutte est sortie du MNT, on arrête de la suivre
                if l < 0 or l >= nb_lignes or c < 0 or c >= nb_colonnes:
                    break

                # La case traversée reçoit la surface de la case de départ
                aire[l, c] = aire[l, c] + aire_maille

    # On renvoie la grille des aires drainées (en m²)
    return aire


def calculer_pente(mnt_corrige, resolution_x, resolution_y):
    """Calcule la pente locale du terrain à partir du MNT corrigé et des pas
    d'espace. Les résolutions sont en mètres (m) et la pente est renvoyée en
    m/m (sans dimension)."""
  
    pente_y, pente_x = np.gradient(mnt_corrige, resolution_y, resolution_x)

    # On combine les deux sens en une seule pente (Pythagore)
    pente = np.sqrt(pente_x ** 2 + pente_y ** 2)

    # On renvoie la grille des pentes (en m/m)
    return pente


def extraire_reseau_hydrographique(aire_drainee, seuil_aire_m2):
    """Extrait un réseau hydrographique binaire à partir d'un seuil d'aire
    drainée accumulée. Le seuil est en mètres carrés (m^2) et la grille
    renvoyée vaut 1 pour le réseau et 0 sur les versants (sans unité)."""

    # (aire_drainee >= seuil) donne vrai/faux pour chaque case ;
    # .astype(int) transforme "vrai" en 1 (rivière) et "faux" en 0 (versant)
    reseau = (aire_drainee >= seuil_aire_m2).astype(int)

    # On renvoie la grille du réseau (1 = rivière, 0 = versant)
    return reseau


def calculer_aire_drainee_rapide(mnt_corrige, resolution_x, resolution_y):
    """Version RAPIDE de l'aire drainée (en m^2), pour les gros MNT.
    Même résultat que calculer_aire_drainee, mais calculé avec topotoolbox."""
   

    # On met le MNT dans un objet "grille" de topotoolbox, avec la taille d'une case
    grille = tt.GridObject()
    grille.z = mnt_corrige.astype("float32")
    grille.cellsize = float(resolution_x)

    # topotoolbox calcule les directions d'écoulement (méthode D8)...
    ecoulement = tt.FlowObject(grille)
    # ...puis, pour chaque case, le NOMBRE de cases qui lui envoient de l'eau
    nb_cases = ecoulement.flow_accumulation().z

    # Nombre de cases x surface d'une case = aire drainée en m²
    aire = nb_cases * (resolution_x * resolution_y)

    # Les cases sans donnée du MNT restent vides (NaN)
    aire[np.isnan(mnt_corrige)] = np.nan
    return aire



# 4. EXPORT RASTERS ET PLANCHE DE CARTES


def exporter_raster(grille, profil_raster, chemin_sortie, unite=""):
    """Enregistre une grille numérique au format GeoTIFF avec ses métadonnées
    géospatiales et son unité. L'unité est fournie sous forme de chaîne de
    caractères (ex. 'm', 'm/m', 'm^2') et le chemin du fichier créé est
    retourné."""

    # On transforme le chemin (texte) en objet Path, plus pratique à manipuler
    chemin_sortie = Path(chemin_sortie)

    # On crée le dossier de destination s'il n'existe pas encore
    chemin_sortie.parent.mkdir(parents=True, exist_ok=True)

    # On copie le profil du MNT d'origine (taille, position, projection...)
    # pour ne pas modifier l'original
    profil = profil_raster.copy()

    # On adapte ce profil à notre grille : format GeoTIFF, 1 seule couche,
    # nombres décimaux (float32) pour que tous les types de grilles passent
    profil.update(driver="GTiff", count=1, dtype="float32")

    # On ouvre le fichier en mode écriture ("w") ; "with" le referme tout seul
    with rasterio.open(chemin_sortie, "w", **profil) as fichier:
        # On écrit la grille dans la couche numéro 1
        fichier.write(grille.astype("float32"), 1)
        # On enregistre l'unité dans les métadonnées du fichier
        fichier.update_tags(unite=unite)

    # On renvoie le chemin du fichier créé
    return chemin_sortie


def generer_planche_cartes(grilles, unites, chemin_figure):
    """Génère et sauvegarde une planche multi-cartes regroupant l'ensemble des
    grilles produites. Chaque grille est associée à son unité (ex. 'm', 'm/m',
    'm^2', '-') et le chemin de la figure enregistrée est retourné."""

    # On transforme le chemin en objet Path et on crée le dossier si besoin
    chemin_figure = Path(chemin_figure)
    chemin_figure.parent.mkdir(parents=True, exist_ok=True)

    # Nombre de cartes à dessiner, rangées sur 2 colonnes maximum
    nb_cartes = len(grilles)
    nb_colonnes = min(2, nb_cartes)
    nb_lignes = int(np.ceil(nb_cartes / nb_colonnes))  # arrondi vers le haut

    # On crée la figure : "fig" = la feuille, "axes" = les cases où dessiner
    fig, axes = plt.subplots(nb_lignes, nb_colonnes,
                             figsize=(6 * nb_colonnes, 5 * nb_lignes),
                             squeeze=False)
    axes = axes.flatten()  # on met toutes les cases à la suite, dans une liste

    # On dessine chaque grille dans sa case
    # (nom = titre de la carte, grille = le tableau de chiffres)
    for i, (nom, grille) in enumerate(grilles.items()):
        carte = axes[i].imshow(grille)  # dessine le tableau en couleurs
        axes[i].set_title(nom)          # titre au-dessus de la carte

        # Barre de couleurs sur le côté, avec l'unité de cette grille
        barre = fig.colorbar(carte, ax=axes[i], shrink=0.8)
        barre.set_label(unites.get(nom, "-"))  # "-" si aucune unité n'est donnée

    # S'il y a des cases vides (ex. 3 cartes sur 4 cases), on les cache
    for j in range(nb_cartes, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()  # évite que les textes se chevauchent

    # On dessine d'abord l'image en mémoire (dans un "tampon")...
    tampon = io.BytesIO()
    fig.savefig(tampon, format="png", dpi=200)
    plt.close(fig)  # libère la mémoire

    # ...puis on écrit d'un coup le contenu dans le fichier
    chemin_figure.write_bytes(tampon.getvalue())

    # On renvoie le chemin de la figure enregistrée
    return chemin_figure



# PROGRAMME PRINCIPAL

if __name__ == "__main__":
    # 1. Chemin du MNT corrigé et dossier où seront enregistrés les résultats
    #    (à adapter : le "r" devant les guillemets est obligatoire)
    chemin_mnt = r"H:\Info_TD\donnees\mnt_corrige.tif"
    dossier_sortie = Path(r"H:\Info_TD\donnees\sorties_SG1")

    # 2. Facteur de réduction : 5 = on garde 1 case sur 5 dans chaque sens
    #    (cases de 25 m au lieu de 5 m, 25 fois moins de cases = beaucoup plus rapide).
    #    Mets 1 pour garder la résolution d'origine (très lourd en mémoire !).
    facteur = 1

    # 3. On lit le MNT (en résolution réduite) : altitudes, taille d'une case, profil
    with rasterio.open(chemin_mnt) as src:
        nb_lignes = src.height // facteur
        nb_colonnes = src.width // facteur
        # On lit le MNT directement à la taille réduite (une case sur "facteur")
        mnt = src.read(1, out_shape=(nb_lignes, nb_colonnes),
                       resampling=Resampling.nearest).astype("float32")
        # Taille d'une case après réduction (en m)
        resolution_x = src.res[0] * src.width / nb_colonnes
        resolution_y = src.res[1] * src.height / nb_lignes
        # Profil géographique adapté à la nouvelle taille de grille
        profil = src.profile
        profil.update(height=nb_lignes, width=nb_colonnes, dtype="float32", nodata=np.nan,
                      transform=src.transform * src.transform.scale(src.width / nb_colonnes,
                                                                    src.height / nb_lignes))
        # Les cases "sans donnée" deviennent vides (NaN)
        if src.nodata is not None:
            mnt[mnt == src.nodata] = np.nan

    print("MNT utilisé :", mnt.shape, "| cases de", resolution_x, "x", resolution_y, "m")

    # 4. Partie 2 : aire drainée (version rapide), pente, réseau
    aire = calculer_aire_drainee_rapide(mnt, resolution_x, resolution_y)
    pente = calculer_pente(mnt, resolution_x, resolution_y)
    reseau = extraire_reseau_hydrographique(np.nan_to_num(aire), 100000).astype("float32")
    reseau[np.isnan(mnt)] = np.nan   # pas de réseau là où il n'y a pas de donnée
    print("Calculs terminés, export en cours...")

    # 5. Partie 4 : on exporte chaque grille avec son unité
    exporter_raster(aire, profil, dossier_sortie / "aire_drainee.tif", "m^2")
    exporter_raster(pente, profil, dossier_sortie / "pente.tif", "m/m")
    exporter_raster(reseau, profil, dossier_sortie / "reseau.tif", "-")

    # 6. Et la planche de cartes
    pas = max(1, 25 // int(round(resolution_x)))   # 5 si cases de 5 m, 1 si 25 m
    generer_planche_cartes({"Altitude": mnt[::pas, ::pas], "Pente": pente[::pas, ::pas],
                           "Aire drainée": np.log10(aire + 1)[::pas, ::pas],
                           "Réseau": reseau[::pas, ::pas]},
                          {"Altitude": "m", "Pente": "m/m",
                           "Aire drainée": "log10 (m^2)", "Réseau": "-"},
                          dossier_sortie / "planche.png")
    print("Terminé")