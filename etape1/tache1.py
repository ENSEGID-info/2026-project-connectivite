# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporaire.
"""

"""Rugosité topographique (RI) et facteur de pondération W (Cavalli et al., 2013)."""
import rasterio
import numpy as np
from scipy import ndimage #fournit les filtres à fenêtre glissante (uniform_filter, maximum_filter)

W_MIN = 0.001  # plancher de W (adimensionnel), évite une division par zéro dans l'IC



def calculer_rugosite(
    Mnt: str,
    Taille_fenetre_pixels: int,
    chemin_sortie: str
) -> str:
    """Calcule l'indice de rugosité RI et l'enregistre en GeoTIFF."""

    with rasterio.open(Mnt) as src:
        profil = src.profile.copy()
        Mnt = src.read(1, masked=True).astype(np.float32).filled(np.nan)

    if Mnt.ndim != 2:
        raise ValueError("Mnt doit être un tableau 2D.")

    n = int(Taille_fenetre_pixels)
    if n < 3 or n % 2 == 0:
        raise ValueError("Taille_fenetre_pixels doit être un entier impair >= 3.")

    z = Mnt.astype(np.float64)
    nan_z = np.isnan(z)

    # 1) Calcul de la topographie résiduelle
    z0 = np.where(nan_z, 0.0, z)

    moy = ndimage.uniform_filter(z0, size=n, mode="nearest")
    residu = z0 - moy

    residu_nan = nan_z | ndimage.maximum_filter(
        nan_z, size=n, mode="nearest"
    )

    residu = np.where(residu_nan, 0.0, residu)

    # 2) Calcul de la rugosité RI
    m1 = ndimage.uniform_filter(residu, size=n, mode="nearest")
    m2 = ndimage.uniform_filter(residu ** 2, size=n, mode="nearest")

    ri = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))

    ri_nan = residu_nan | ndimage.maximum_filter(
        residu_nan, size=n, mode="nearest"
    )

    ri[ri_nan] = np.nan
    ri = ri.astype(np.float32)

    # 3) Préparation du fichier GeoTIFF
    profil.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=np.nan,
        compress="deflate"
    )

    # 4) Export du raster
    with rasterio.open(chemin_sortie, "w", **profil) as dst:
        dst.write(ri, 1)

    return chemin_sortie





def calculer_facteur_ponderation_w(
    Rugosite: str,
    chemin_sortie: str,
    Methode: str = "cavalli"
) -> str:
    """Calcule le facteur W à partir du fichier RI et l'enregistre en GeoTIFF."""

    # Lecture du fichier de rugosité
    with rasterio.open(Rugosite) as src:
        profil = src.profile.copy()
        Rugosite = src.read(1, masked=True).astype(np.float32).filled(np.nan)

    if Rugosite.ndim != 2:
        raise ValueError("Rugosite doit être un tableau 2D.")

    if Methode != "cavalli":
        raise ValueError("Methode inconnue : seule 'cavalli' est disponible.")

    # Cas particulier : tout est NaN
    if np.isnan(Rugosite).all():
        w = np.full(Rugosite.shape, np.nan, dtype=np.float32)

    else:
        ri_max = np.nanmax(Rugosite)

        if ri_max == 0:
            w = np.ones(Rugosite.shape, dtype=np.float32)
            w[np.isnan(Rugosite)] = np.nan
        else:
            w = 1 - Rugosite / ri_max
            w = np.clip(w, W_MIN, 1.0)

    w = w.astype(np.float32)

    # Export GeoTIFF
    profil.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=np.nan,
        compress="deflate"
    )

    with rasterio.open(chemin_sortie, "w", **profil) as dst:
        dst.write(w, 1)

    return chemin_sortie









