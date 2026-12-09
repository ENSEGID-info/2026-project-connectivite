# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporaire.
"""

"""Rugosité topographique (RI) et facteur de pondération W (Cavalli et al., 2013)."""
import numpy as np
from scipy import ndimage

W_MIN = 0.001  # plancher de W (adimensionnel), évite une division par zéro dans l'IC


def calculer_rugosite(Mnt: np.ndarray, Taille_fenetre_pixels: int) -> np.ndarray:
    """Calcule l'indice de rugosité RI : écart-type de la topographie résiduelle.

    La topographie résiduelle vaut l'altitude moins sa moyenne sur la fenêtre
    glissante. RI est l'écart-type (population, ddof = 0) de ces résidus sur la
    même fenêtre. Les bords sont prolongés en répétant les pixels du bord.

    Parameters
    ----------
    Mnt : np.ndarray
        Altitudes en m, tableau 2D (float32 ou float64). Le NoData est NaN.
    Taille_fenetre_pixels : int
        Côté de la fenêtre carrée, en pixels (sans unité), impair et >= 3.

    Returns
    -------
    rugosite : np.ndarray
        Tableau 2D float32 de même forme que Mnt, en m, valeurs >= 0.
        NaN si la fenêtre contient un NaN.
    """
    if Mnt.ndim != 2:
        raise ValueError("Mnt doit être un tableau 2D.")
    n = int(Taille_fenetre_pixels)
    if n < 3 or n % 2 == 0:
        raise ValueError("Taille_fenetre_pixels doit être un entier impair >= 3.")

    z = Mnt.astype(np.float64)
    nan_z = np.isnan(z)

    # 1) topographie résiduelle = altitude - moyenne locale
    z0 = np.where(nan_z, 0.0, z)
    moy = ndimage.uniform_filter(z0, size=n, mode="nearest")
    residu = z0 - moy
    # fenêtre contenant un NaN -> résidu invalide (maximum_filter évite que
    # le NaN se propage dans la somme glissante de uniform_filter)
    residu_nan = nan_z | ndimage.maximum_filter(nan_z, size=n, mode="nearest")
    residu = np.where(residu_nan, 0.0, residu)

    # 2) RI = écart-type des résidus sur la fenêtre : racine(E[r^2] - E[r]^2)
    m1 = ndimage.uniform_filter(residu, size=n, mode="nearest")
    m2 = ndimage.uniform_filter(residu ** 2, size=n, mode="nearest")
    ri = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))
    ri_nan = residu_nan | ndimage.maximum_filter(residu_nan, size=n, mode="nearest")
    ri[ri_nan] = np.nan
    return ri.astype(np.float32)

"""Rugosité topographique (RI) et facteur de pondération W (Cavalli et al., 2013)."""


W_MIN = 0.001  # plancher de W (adimensionnel), évite une division par zéro dans l'IC


def calculer_rugosite(Mnt: np.ndarray, Taille_fenetre_pixels: int) -> np.ndarray:
    """Calcule l'indice de rugosité RI : écart-type de la topographie résiduelle.

    La topographie résiduelle vaut l'altitude moins sa moyenne sur la fenêtre
    glissante. RI est l'écart-type (population, ddof = 0) de ces résidus sur la
    même fenêtre. Les bords sont prolongés en répétant les pixels du bord.

    Parameters
    ----------
    Mnt : np.ndarray
        Altitudes en m, tableau 2D (float32 ou float64). Le NoData est NaN.
    Taille_fenetre_pixels : int
        Côté de la fenêtre carrée, en pixels (sans unité), impair et >= 3.

    Returns
    -------
    rugosite : np.ndarray
        Tableau 2D float32 de même forme que Mnt, en m, valeurs >= 0.
        NaN si la fenêtre contient un NaN.
    """
    if Mnt.ndim != 2:
        raise ValueError("Mnt doit être un tableau 2D.")
    n = int(Taille_fenetre_pixels)
    if n < 3 or n % 2 == 0:
        raise ValueError("Taille_fenetre_pixels doit être un entier impair >= 3.")

    z = Mnt.astype(np.float64)
    nan_z = np.isnan(z)

    # 1) topographie résiduelle = altitude - moyenne locale
    z0 = np.where(nan_z, 0.0, z)
    moy = ndimage.uniform_filter(z0, size=n, mode="nearest")
    residu = z0 - moy
    # fenêtre contenant un NaN -> résidu invalide (maximum_filter évite que
    # le NaN se propage dans la somme glissante de uniform_filter)
    residu_nan = nan_z | ndimage.maximum_filter(nan_z, size=n, mode="nearest")
    residu = np.where(residu_nan, 0.0, residu)

    # 2) RI = écart-type des résidus sur la fenêtre : racine(E[r^2] - E[r]^2)
    m1 = ndimage.uniform_filter(residu, size=n, mode="nearest")
    m2 = ndimage.uniform_filter(residu ** 2, size=n, mode="nearest")
    ri = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))
    ri_nan = residu_nan | ndimage.maximum_filter(residu_nan, size=n, mode="nearest")
    ri[ri_nan] = np.nan
    return ri.astype(np.float32)#Tugdual