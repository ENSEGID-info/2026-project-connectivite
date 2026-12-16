# -*- coding: utf-8 -*-
"""
Éditeur de Spyder

Ceci est un script temporaire.
"""

"""Rugosité topographique (RI) et facteur de pondération W (Cavalli et al., 2013)."""
import numpy as np
from scipy import ndimage #fournit les filtres à fenêtre glissante (uniform_filter, maximum_filter)

W_MIN = 0.001  # plancher de W (adimensionnel), évite une division par zéro dans l'IC


def calculer_rugosite(Mnt: np.ndarray, Taille_fenetre_pixels: int) -> np.ndarray:
    #la fonction prend le MNT et la taille de la fenêtre, et renvoie un tableau de même forme.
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
<<<<<<< HEAD
=======
    Mnt = np.loadtxt(Mnt,skiprows=6)
>>>>>>> develop
    if Mnt.ndim != 2:
        raise ValueError("Mnt doit être un tableau 2D.")
    n = int(Taille_fenetre_pixels) #convertit en entier et donne un nom court.
    if n < 3 or n % 2 == 0:
        raise ValueError("Taille_fenetre_pixels doit être un entier impair >= 3.")
    #refuse les fenêtres trop petites ou paires. Une fenêtre impaire a un pixel central.
    
    z = Mnt.astype(np.float64) # on passe en float 64 pour limiter les erreurs d'imprecision
    
    nan_z = np.isnan(z) #masque booléen des pixels NoData.
    
    # 1) topographie résiduelle = altitude - moyenne locale
    z0 = np.where(nan_z, 0.0, z) #remplace les NaN par 0 pour qu'ils ne contaminent pas les sommes glissantes.
    
    moy = ndimage.uniform_filter(z0, size=n, mode="nearest") #moyenne de chaque fenêtre n×n. mode="nearest" recopie le pixel du bord pour combler les voisins manquants.
    
    residu = z0 - moy #altitude moins moyenne locale. C'est le résidu
    # fenêtre contenant un NaN -> résidu invalide (maximum_filter évite que
    # le NaN se propage dans la somme glissante de uniform_filter)
    
    residu_nan = nan_z | ndimage.maximum_filter(nan_z, size=n, mode="nearest")
    
    residu = np.where(residu_nan, 0.0, residu)

    # 2) RI = écart-type des résidus sur la fenêtre : racine(E[r^2] - E[r]^2)
    m1 = ndimage.uniform_filter(residu, size=n, mode="nearest") #moyenne des résidus sur la fenêtre. Elle n'est pas forcément nulle, car les résidus sont centrés pixel par pixel et non fenêtre par fenêtre.
    
    m2 = ndimage.uniform_filter(residu ** 2, size=n, mode="nearest") #moyenne des carrés des résidus.
    
    ri = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0)) #écart-type = √(E[r²] − E[r]²). Le np.maximum(..., 0.0) évite une racine de nombre négatif quand les arrondis donnent un tout petit négatif (par exemple −1e-17).
    
    ri_nan = residu_nan | ndimage.maximum_filter(residu_nan, size=n, mode="nearest") #second passage de masque. Un résidu invalide rend invalide l'écart-type de toute fenêtre qui le contient. C'est pourquoi la zone de NaN s'élargit deux fois.
    
    ri[ri_nan] = np.nan #remet NaN sur tous ces pixels.
    
    return ri.astype(np.float32) #repasse en float32 pour économiser la mémoire.


def calculer_facteur_ponderation_w(Rugosite: np.ndarray, Methode: str = "cavalli") -> np.ndarray:
    """Calcule le facteur de pondération W à partir de la rugosité RI.

    W = 1 - RI / RI_max, avec RI_max le maximum de la grille (NaN ignorés).
    W vaut 1 pour un terrain lisse et tend vers 0 pour le terrain le plus rugueux.
    W est borné entre W_MIN et 1 pour éviter une division par zéro dans l'IC.

    Parameters
    ----------
    Rugosite : np.ndarray
        Indice de rugosité RI en m, tableau 2D float32. Le NoData est NaN.
    Methode : str
        Méthode de calcul, "cavalli" par défaut (seule méthode disponible).

    Returns
    -------
    w : np.ndarray
        Tableau 2D float32 de même forme que Rugosite, sans unité,
        valeurs entre 0.001 et 1. NaN là où Rugosite est NaN.
    """
    if Rugosite.ndim != 2:
        raise ValueError("Rugosite doit être un tableau 2D.")
    if Methode != "cavalli":
        raise ValueError("Methode inconnue : seule 'cavalli' est disponible.")

    # cas particulier 1 : tout est NaN -> on renvoie du NaN
    if np.isnan(Rugosite).all(): #teste si toutes les cases sont NaN. Dans ce cas, np.nanmax n'aurait rien à calculer, donc on renvoie directement un tableau de NaN.
        return np.full(Rugosite.shape, np.nan, dtype=np.float32) #renvoie un tableau de NaN en float

    ri_max = np.nanmax(Rugosite) #maximum de tout le tableau en ignorant les NaN

    # cas particulier 2 : terrain parfaitement lisse -> W = 1 partout
    
    if ri_max == 0: #si le maximum est 0, tout le terrain a une rugosité nulle
        w = np.ones(Rugosite.shape) #crée un tableau de 1, de la même forme que Rugosite. Terrain lisse donc W = 1 partout.
        w[np.isnan(Rugosite)] = np.nan #on remet NaN aux endroits qui étaient NaN dans la rugosité
    
    else: #tous les autres cas, c'est-à-dire ri_max > 0
        w = 1 - Rugosite / ri_max #la formule de W, appliquée à tout le tableau d'un coup
        w = np.clip(w, W_MIN, 1.0)   #force toutes les valeurs à rester entre W_MIN (0,001) et 1,0. Les valeurs inférieures à 0,001 deviennent 0,001 : c'est ce qui transforme le 0 de la bosse en 0,001. Le plafond à 1,0 est une simple sécurité. Les NaN ne sont pas modifiés.

    return w.astype(np.float32) #on repasse en float32 pour economiser de la mémoire

<<<<<<< HEAD
=======
# deuxieme essai des fonctions
import numpy as np
from scipy import ndimage


def calculer_rugosite2(
    Mnt: np.ndarray,
    Taille_fenetre_pixels: int
) -> np.ndarray:
    """
    Calcule l'indice de rugosité topographique RI.

    RI correspond à l'écart-type (population, ddof=0)
    de la topographie résiduelle dans une fenêtre glissante.

    Paramètres
    ----------
    Mnt : np.ndarray
        Tableau 2D du modèle numérique de terrain, en mètres.
        Les valeurs manquantes sont représentées par NaN.

    Taille_fenetre_pixels : int
        Taille impaire de la fenêtre glissante, en pixels.

    Retour
    ------
    np.ndarray
        Tableau 2D de rugosité RI, en mètres, de type float32.
    """

    # Vérification des dimensions
    if Mnt.ndim != 2:
        raise ValueError("Le MNT doit être un tableau 2D.")

    # Vérification de la taille de fenêtre
    n = Taille_fenetre_pixels

    if n < 3 or n % 2 == 0:
        raise ValueError("La taille de fenêtre doit être impaire et >= 3.")

    # Conversion en float64 pour limiter les erreurs numériques
    z = Mnt.astype(np.float64)

    # Identification des pixels valides
    valide = np.isfinite(z)

    # Remplacement temporaire des NaN par 0
    z0 = np.where(valide, z, 0.0)

    # Calcul du nombre de pixels valides dans chaque fenêtre
    nombre = ndimage.uniform_filter(
        valide.astype(float),
        size=n,
        mode="nearest"
    )

    # Calcul de la moyenne locale des altitudes
    somme = ndimage.uniform_filter(
        z0,
        size=n,
        mode="nearest"
    )

    moyenne = np.divide(
        somme,
        nombre,
        out=np.zeros_like(somme),
        where=nombre > 0
    )

    # Calcul de la topographie résiduelle
    residu = np.where(valide, z - moyenne, 0.0)

    # Calcul de la moyenne locale des résidus
    moyenne_residu = ndimage.uniform_filter(
        residu,
        size=n,
        mode="nearest"
    )

    # Calcul de la moyenne locale des résidus au carré
    moyenne_residu_carre = ndimage.uniform_filter(
        residu**2,
        size=n,
        mode="nearest"
    )

    # Variance de population : E(X²) - E(X)²
    variance = moyenne_residu_carre - moyenne_residu**2

    # Écart-type de population
    RI = np.sqrt(np.maximum(variance, 0.0))

    # Détection des fenêtres contenant au moins un NaN
    fenetre_invalide = ndimage.maximum_filter(
        (~valide).astype(np.uint8),
        size=n,
        mode="nearest"
    ) > 0

    # Application de la règle NoData de la partie D
    RI[fenetre_invalide] = np.nan

    # Retour au format demandé
    return RI.astype(np.float32)




import numpy as np

W_MIN = 0.001


def calculer_facteur_ponderation_w2(
    Rugosite: np.ndarray,
    Methode: str = "cavalli"
) -> np.ndarray:
    """
    Calcule le facteur de pondération W à partir de la rugosité RI.

    Paramètres
    ----------
    Rugosite : np.ndarray
        Tableau 2D de rugosité topographique, en mètres.

    Methode : str
        Méthode de calcul. Par défaut : "cavalli".

    Retour
    ------
    np.ndarray
        Tableau 2D du facteur W, de type float32,
        sans unité et compris entre 0.001 et 1.
    """

    # Vérification des dimensions
    if Rugosite.ndim != 2:
        raise ValueError("La rugosité doit être un tableau 2D.")

    # Vérification de la méthode
    if Methode.lower() != "cavalli":
        raise ValueError("Méthode inconnue. Utiliser 'cavalli'.")

    # Conversion en float64 pour les calculs
    RI = Rugosite.astype(np.float64)

    # Identification des valeurs valides
    valide = np.isfinite(RI)

    # Vérification de la non-négativité de la rugosité
    if np.any(RI[valide] < 0):
        raise ValueError("Les valeurs de rugosité doivent être positives ou nulles.")

    # Création du tableau de sortie
    W = np.full(RI.shape, np.nan, dtype=np.float64)

    # Recherche du maximum en ignorant les NaN
    if np.any(valide):

        RI_max = np.max(RI[valide])

        # Cas d'un terrain parfaitement lisse
        if RI_max == 0:
            W[valide] = 1.0

        else:
            # Application de la formule de Cavalli
            W[valide] = 1.0 - RI[valide] / RI_max

            # Imposition de la valeur minimale
            W[valide] = np.maximum(W[valide], W_MIN)

    # Retour au format demandé
    return W.astype(np.float32)


>>>>>>> develop




