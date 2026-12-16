# -*- coding: utf-8 -*-
"""
Created on Tue Dec 15 16:14:16 2026

@author: ctraoredelav
"""

from pathlib import Path

import numpy as np
import rasterio
import io
import matplotlib.pyplot as plt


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
    chemin_figure = Path(chemin_figure)
    chemin_figure.parent.mkdir(parents=True, exist_ok=True)

    # Nombre de cartes à dessiner, puis on les range sur 2 colonnes maximum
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


# ---- Test : s'exécute seulement quand on lance ce fichier avec F5 ----
if __name__ == "__main__":
    # Deux petites grilles bidon
    z = np.arange(16, dtype=float).reshape(4, 4)
    pente = z / 100

    # Profil minimal d'un raster (taille 4x4, mailles de 10 m)
    profil = {
        "height": 4, "width": 4, "crs": "EPSG:2154",
        "transform": rasterio.transform.from_origin(0, 40, 10, 10),
    }

    print(exporter_raster(z, profil, "test_sorties/mnt.tif", "m"))
    print(generer_planche_cartes({"Altitude": z, "Pente": pente},
                                 {"Altitude": "m", "Pente": "m/m"},
                                 "test_sorties/planche.png"))