from __future__ import annotations

import gzip
import os
import re
import unicodedata
import warnings
import zipfile
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import scipy.ndimage as ndi
import topotoolbox as tt
from affine import Affine
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import rasterize, shapes
from rasterio.transform import from_origin
from pyproj import Transformer
from shapely import STRtree
from shapely.affinity import affine_transform
from shapely.geometry import Point, box, shape


# ====================================================================================
# Utilitaires : chemins, lecture de CSV, détection des colonnes
# ====================================================================================

def sans_accents(texte: str) -> str:
    """Minuscules, sans accents ni espaces autour."""
    decompose = unicodedata.normalize("NFKD", str(texte))
    return "".join(c for c in decompose if not unicodedata.combining(c)).lower().strip()


def resoudre_chemin(chemin: str) -> Path:
    """Chemin normal, ou chemin passant dans un .zip (le zip est extrait à côté, une seule fois)."""
    texte = str(chemin)
    position = texte.lower().find(".zip")
    if position == -1:
        return Path(texte)
    chemin_zip = Path(texte[:position + 4])
    reste = texte[position + 4:].lstrip("\\/").replace("\\", "/")
    dossier_extrait = chemin_zip.with_name(chemin_zip.stem + "_extrait")
    cible = dossier_extrait / reste if reste else dossier_extrait
    if not cible.exists():
        with zipfile.ZipFile(chemin_zip) as archive:
            prefixe = reste.rstrip("/")
            membres = [m for m in archive.namelist()
                       if not prefixe or m.replace("\\", "/") == prefixe
                       or m.replace("\\", "/").startswith(prefixe + "/")]
            archive.extractall(dossier_extrait, members=membres or None)
    return cible


def chercher_fichier(racine: str, mots_dans_nom: list, extensions: tuple) -> Path:
    """Premier fichier sous `racine` dont le nom contient tous les mots et finit par une extension."""
    racine = resoudre_chemin(racine)
    for chemin in sorted(racine.rglob("*")):
        nom = sans_accents(chemin.name)
        if chemin.is_file() and nom.endswith(extensions) and all(m in nom for m in mots_dans_nom):
            return chemin
    raise FileNotFoundError(f"Aucun fichier {extensions} contenant {mots_dans_nom} sous {racine}")


def detecter_format_csv(chemin: str) -> tuple:
    """Détecte (séparateur, séparateur décimal, encodage) d'un CSV, éventuellement .gz."""
    ouvrir = gzip.open if str(chemin).lower().endswith(".gz") else open
    with ouvrir(chemin, "rb") as fichier:
        brut = fichier.read(50000)
    brut = brut[:brut.rfind(b"\n")] if b"\n" in brut else brut
    try:
        texte, encodage = brut.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        texte, encodage = brut.decode("latin-1"), "latin-1"
    lignes = texte.splitlines()
    entete = lignes[0] if lignes else ""
    separateur = max([";", ",", "\t"], key=entete.count)
    corps = "\n".join(lignes[1:200])
    decimal = "," if (separateur != "," and re.search(r"\d,\d", corps)
                      and not re.search(r"\d\.\d", corps)) else "."
    return separateur, decimal, encodage


def trouver_colonne(colonnes: list, candidats: list):
    """Première colonne dont le nom (sans accents, ponctuation ni casse) est dans `candidats`."""
    simples = {re.sub(r"[^a-z0-9]", "", sans_accents(c)): c for c in colonnes}
    for candidat in candidats:
        cle = re.sub(r"[^a-z0-9]", "", sans_accents(candidat))
        if cle in simples:
            return simples[cle]
    return None


def detecter_colonnes_bdmvt(colonnes: list) -> dict:
    """Colonnes id / type / date / x / y et CRS de la BDMvt."""
    couples = [("x_l93_fromlonlat", "y_l93_fromlonlat", "EPSG:2154"), ("x_l93", "y_l93", "EPSG:2154"),
               ("longitudedoubleprec", "latitudedoubleprec", "EPSG:4326"),
               ("longitude", "latitude", "EPSG:4326"), ("lon", "lat", "EPSG:4326")]
    x = y = crs = None
    for cx, cy, code in couples:
        trouve_x, trouve_y = trouver_colonne(colonnes, [cx]), trouver_colonne(colonnes, [cy])
        if trouve_x and trouve_y:
            x, y, crs = trouve_x, trouve_y, code
            break
    type_col = trouver_colonne(colonnes, ["libelletype", "type_mouvement", "typemvt", "type"])
    if x is None or type_col is None:
        raise ValueError("Colonnes de la BDMvt non reconnues. Colonnes trouvées : "
                         + ", ".join(map(str, colonnes)) + ". Renseigner CONFIG['colonnes_bdmvt'].")
    return {"id": trouver_colonne(colonnes, ["idmvt", "identifiant", "id", "objectid"]),
            "type": type_col,
            "date": trouver_colonne(colonnes, ["datedebut", "date_debut", "date"]),
            "x": x, "y": y, "crs": crs}


def detecter_colonnes_bdrtm(colonnes: list) -> dict:
    """Colonnes type / nature / id / date (ou an, mois, jour) de la BD-RTM."""
    type_col = trouver_colonne(colonnes, ["ev_pheno", "phenomene", "phen", "typephenomene", "type_phen",
                                          "type_evenement", "typeevt", "type", "libelle", "nature"])
    if type_col is None:
        raise ValueError("Colonne du type de phénomène de la BD-RTM non reconnue. Colonnes trouvées : "
                         + ", ".join(map(str, colonnes)) + ". Renseigner CONFIG['colonnes_bdrtm'].")
    nature = trouver_colonne(colonnes, ["ev_nature", "nature"])
    return {"type": type_col,
            "nature": nature if nature != type_col else None,
            "id": trouver_colonne(colonnes, ["ev_code", "id", "identifiant", "idrtm", "id_evt", "numero", "objectid"]),
            "date": trouver_colonne(colonnes, ["date", "date_evt", "dateevt", "datedebut", "date_debut",
                                               "date_evenement", "dateevenement"]),
            "an": trouver_colonne(colonnes, ["an_evt", "annee", "an"]),
            "mois": trouver_colonne(colonnes, ["mois_evt", "mois"]),
            "jour": trouver_colonne(colonnes, ["jour_evt", "jour"])}


def construire_date_evenement(annee: pd.Series, mois: pd.Series, jour: pd.Series) -> pd.Series:
    """Date à partir de l'année, du mois et du jour (mois inconnu -> juillet, jour inconnu -> 15)."""
    annee = pd.to_numeric(annee, errors="coerce")
    mois = pd.to_numeric(mois, errors="coerce")
    jour = pd.to_numeric(jour, errors="coerce")
    mois = mois.where(mois.between(1, 12), 7)
    jour = jour.where(jour.between(1, 31), 15).clip(upper=28)
    return pd.to_datetime(pd.DataFrame({"year": annee, "month": mois, "day": jour}), errors="coerce")


def categoriser_type(libelle: str) -> str:
    """Regroupe un libellé en : glissement, chute, ecoulement_torrentiel, deformation_lente, autre."""
    t = sans_accents(libelle)
    if "glissement" in t:
        return "glissement"
    if any(m in t for m in ("chute", "eboul", "ecroul", "rocher", "bloc", "pierre")):
        return "chute"
    if any(m in t for m in ("coulee", "lave", "torrentiel")):
        return "ecoulement_torrentiel"
    if any(m in t for m in ("tassement", "affaissement", "fluage", "retrait", "gonflement",
                            "deformation", "solifluxion")):
        return "deformation_lente"
    return "autre"


def est_mouvement_de_terrain(libelle: str) -> bool:
    """Faux pour les crues, avalanches et inondations (ce ne sont pas des mouvements de terrain)."""
    t = sans_accents(libelle)
    if any(m in t for m in ("crue", "avalanche", "inond")):
        return False
    return categoriser_type(libelle) != "autre" or any(m in t for m in ("mouvement", "effondrement"))


# ====================================================================================
# A. Harmonisation des deux inventaires, sans doublons
# ====================================================================================

def charger_inventaire_csv(chemin_fichier: str, colonne_x: str, colonne_y: str, crs_source: str,
                           separateur: str = ";", encodage: str = "utf-8", decimal: str = ".",
                           crs_cible: str = "EPSG:2154") -> gpd.GeoDataFrame:
    """Lit un CSV avec colonnes x / y et renvoie des points en Lambert 93."""
    donnees = pd.read_csv(chemin_fichier, sep=separateur, encoding=encodage, decimal=decimal)
    for colonne in (colonne_x, colonne_y):
        if colonne not in donnees.columns:
            raise KeyError(f"Colonne absente du CSV : {colonne}")
        donnees[colonne] = pd.to_numeric(donnees[colonne], errors="coerce")
    donnees = donnees.dropna(subset=[colonne_x, colonne_y]).reset_index(drop=True)
    points = gpd.points_from_xy(donnees[colonne_x], donnees[colonne_y])
    return gpd.GeoDataFrame(donnees, geometry=points, crs=crs_source).to_crs(crs_cible)


def deviner_crs_france(couche: gpd.GeoDataFrame, candidats: tuple = ("EPSG:4326", "EPSG:2154", "EPSG:27572")) -> str:
    """Devine le système de coordonnées d'une couche sans .prj : le seul candidat qui place la couche en France."""
    x0, y0, x1, y1 = couche.total_bounds
    retenus = []
    for code in candidats:
        passage = Transformer.from_crs(code, "EPSG:4326", always_xy=True)
        lons, lats = passage.transform([x0, x1], [y0, y1])
        if np.all(np.isfinite(lons)) and np.all((-6 <= np.array(lons)) & (np.array(lons) <= 10)) \
                and np.all((41 <= np.array(lats)) & (np.array(lats) <= 52)):
            retenus.append(code)
    if len(retenus) != 1:
        raise ValueError(f"Système de coordonnées impossible à deviner (emprise {x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f} ; "
                         f"candidats compatibles : {retenus}). Renseigner CONFIG['crs_onf_defaut'].")
    return retenus[0]


def charger_shp_onf_dossier(dossier: str, crs_cible: str = "EPSG:2154",
                            crs_defaut: str | None = None) -> gpd.GeoDataFrame:
    """Réunit tous les .shp d'un dossier ONF (BD-RTM) en points Lambert 93, sans lignes strictement identiques."""
    # Si un .shx manque, GDAL le reconstruit (le .dbf et le .prj restent nécessaires)
    os.environ.setdefault("SHAPE_RESTORE_SHX", "YES")
    fichiers = sorted(resoudre_chemin(dossier).rglob("*.shp"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier .shp dans {dossier}")
    couches = []
    for fichier in fichiers:
        couche = gpd.read_file(fichier)
        couche = couche[couche.geometry.notna() & ~couche.geometry.is_empty]
        if len(couche) == 0:
            continue
        if couche.crs is None:                         # .prj manquant
            crs = crs_defaut or deviner_crs_france(couche)
            print(f"BD-RTM : {fichier.name} sans .prj, système de coordonnées retenu : {crs}")
            couche = couche.set_crs(crs)
        # Un événement doit être un point : lignes et polygones sont remplacés par un point intérieur
        if not (couche.geometry.geom_type == "Point").all():
            couche = couche.copy()
            couche["geometry"] = couche.geometry.representative_point()
        couches.append(couche.to_crs(crs_cible))
        print(f"BD-RTM : {fichier.name} lu ({len(couche)} lignes)")
    if not couches:
        raise ValueError(f"Les fichiers .shp de {dossier} ne contiennent aucun événement localisé.")
    reunion = pd.concat(couches, ignore_index=True)
    # Un même événement présent dans deux fichiers (mêmes attributs, même position) n'est gardé qu'une fois
    attributs = reunion.drop(columns="geometry").assign(_geom=reunion.geometry.to_wkb())
    doublons = attributs.duplicated().to_numpy()
    if doublons.any():
        print(f"BD-RTM : {int(doublons.sum())} lignes identiques entre fichiers supprimées")
    reunion = reunion[~doublons].reset_index(drop=True)
    return gpd.GeoDataFrame(reunion, geometry="geometry", crs=crs_cible)


def filtrer_mouvements_de_terrain(inventaire: gpd.GeoDataFrame, colonne_type: str,
                                  types_a_garder: list) -> gpd.GeoDataFrame:
    """Ne garde que les lignes dont le type est dans `types_a_garder`."""
    if colonne_type not in inventaire.columns:
        raise KeyError(f"Colonne absente de l'inventaire : {colonne_type}")
    types_nettoyes = inventaire[colonne_type].astype("string").str.strip()
    masque = types_nettoyes.isin([str(t).strip() for t in types_a_garder])
    return inventaire[masque.fillna(False).to_numpy()].copy()


def harmoniser_colonnes(inventaire: gpd.GeoDataFrame, source: str,
                        correspondance_colonnes: dict) -> gpd.GeoDataFrame:
    """Colonnes communes : id_evenement, source, type_evenement, date_evenement, volume_m3, geometry."""
    inv = inventaire.rename(columns=correspondance_colonnes).copy()
    inv = inv.loc[:, ~inv.columns.duplicated()]
    if "id_evenement" in inv.columns:
        identifiants = inv["id_evenement"].astype(str)
    else:
        identifiants = pd.Series(inv.index.astype(str), index=inv.index)
    inv["id_evenement"] = source + "_" + identifiants
    inv["source"] = source
    if "type_evenement" not in inv.columns:
        inv["type_evenement"] = pd.NA
    if "date_evenement" in inv.columns:
        brutes = inv["date_evenement"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(brutes, errors="coerce")
            illisibles = dates.isna() & brutes.notna()
            if illisibles.any():                       # formats JJ/MM/AAAA
                dates[illisibles] = pd.to_datetime(brutes[illisibles], errors="coerce", dayfirst=True)
        inv["date_evenement"] = dates
    else:
        inv["date_evenement"] = pd.NaT
    inv["volume_m3"] = pd.to_numeric(inv["volume_m3"], errors="coerce") if "volume_m3" in inv.columns else np.nan
    colonnes = ["id_evenement", "source", "type_evenement", "date_evenement", "volume_m3", "geometry"]
    return gpd.GeoDataFrame(inv[colonnes], geometry="geometry", crs=inventaire.crs).reset_index(drop=True)


def harmoniser_categories(inventaire: gpd.GeoDataFrame, correspondance_types: dict) -> gpd.GeoDataFrame:
    """Remplace type_evenement par sa catégorie (glissement, chute, ...) ; inconnu -> 'autre'."""
    inv = inventaire.copy()
    types = inv["type_evenement"].astype("string").str.strip()
    inv["type_evenement"] = types.map(correspondance_types).fillna("autre").astype(str)
    return inv


def detecter_doublons(inventaire_a: gpd.GeoDataFrame, inventaire_b: gpd.GeoDataFrame,
                      distance_max_m: float = 50.0, ecart_max_jours: int = 365) -> pd.DataFrame:
    """Paires (id_a, id_b) à moins de `distance_max_m` et, si les dates sont connues, de `ecart_max_jours`."""
    colonnes_sortie = ["id_a", "id_b", "distance_m"]
    if inventaire_a.crs != inventaire_b.crs:
        raise ValueError("Les deux inventaires doivent avoir le même système de coordonnées.")
    if len(inventaire_a) == 0 or len(inventaire_b) == 0:
        return pd.DataFrame(columns=colonnes_sortie)
    arbre = STRtree(inventaire_b.geometry.values)
    indices_a, indices_b = arbre.query(inventaire_a.geometry.values, predicate="dwithin",
                                       distance=distance_max_m)
    if len(indices_a) == 0:
        return pd.DataFrame(columns=colonnes_sortie)
    evt_a = inventaire_a.iloc[indices_a].reset_index(drop=True)
    evt_b = inventaire_b.iloc[indices_b].reset_index(drop=True)
    distances = evt_a.geometry.distance(evt_b.geometry)
    ecart_jours = (evt_a["date_evenement"] - evt_b["date_evenement"]).abs().dt.days
    dates_connues = evt_a["date_evenement"].notna() & evt_b["date_evenement"].notna()
    date_ok = ~dates_connues | (ecart_jours <= ecart_max_jours)
    paires = pd.DataFrame({"id_a": evt_a["id_evenement"], "id_b": evt_b["id_evenement"],
                           "distance_m": distances})[date_ok]
    return paires.sort_values(["id_a", "distance_m"]).reset_index(drop=True)


def fusionner_inventaires(inventaire_a: gpd.GeoDataFrame, inventaire_b: gpd.GeoDataFrame,
                          paires_doublons: pd.DataFrame) -> gpd.GeoDataFrame:
    """Union des deux inventaires ; un doublon est gardé une fois (ligne de A)."""
    if inventaire_a.crs != inventaire_b.crs:
        raise ValueError("Les deux inventaires doivent avoir le même système de coordonnées.")
    reste_b = inventaire_b[~inventaire_b["id_evenement"].isin(set(paires_doublons["id_b"]))]
    union = pd.concat([inventaire_a, reste_b], ignore_index=True)
    inventaire_unique = gpd.GeoDataFrame(union, geometry="geometry", crs=inventaire_a.crs)
    if inventaire_unique["id_evenement"].duplicated().any():
        raise ValueError("Les identifiants d'événements ne sont pas uniques après fusion.")
    return inventaire_unique


def charger_inventaire_bdmvt(config: dict) -> gpd.GeoDataFrame:
    """Inventaire 1 : BDMvt (CSV du département 64), harmonisé."""
    chemin = config["fichier_bdmvt"] or chercher_fichier(
        config["dossier_bdmvt"], ["mvt_dptlist_64"], (".csv", ".csv.gz", ".txt"))
    separateur, decimal, encodage = detecter_format_csv(chemin)
    separateur = config["separateur_bdmvt"] or separateur
    encodage = config["encodage_bdmvt"] or encodage
    entete = pd.read_csv(chemin, sep=separateur, encoding=encodage, nrows=0).columns.tolist()
    col = config["colonnes_bdmvt"] or detecter_colonnes_bdmvt(entete)
    print(f"BDMvt : {Path(chemin).name} | séparateur {separateur!r} | colonnes {col}")
    bdmvt = charger_inventaire_csv(str(chemin), col["x"], col["y"], col["crs"], separateur, encodage, decimal)
    if len(bdmvt) == 0:
        raise ValueError("Aucun événement de la BDMvt n'a de coordonnées lisibles.")
    correspondance = {col["type"]: "type_evenement"}
    for source, nom in ((col["id"], "id_evenement"), (col["date"], "date_evenement")):
        if source:
            correspondance[source] = nom
    return harmoniser_colonnes(bdmvt, "BDMvt", correspondance)


def charger_inventaire_onf(config: dict) -> gpd.GeoDataFrame:
    """Inventaire 2 : BD-RTM de l'ONF (fichiers .shp du dossier), mouvements de terrain seulement, harmonisé."""
    bdrtm = charger_shp_onf_dossier(config["dossier_onf_shp"], crs_defaut=config["crs_onf_defaut"])
    col = config["colonnes_bdrtm"] or detecter_colonnes_bdrtm(bdrtm.columns.tolist())
   
    print(f"BD-RTM (ONF) : {len(bdrtm)} lignes | colonnes {col}")

    # Récupération des libellés descriptifs
    phenomene = bdrtm[col["type"]].astype("string").str.strip()

    if col.get("nature"):
        nature = bdrtm[col["nature"]].astype("string").str.strip()
        bdrtm["_type_final"] = nature.where(
            nature.notna() & (nature != ""), phenomene
        )
    else:
        bdrtm["_type_final"] = phenomene

    # Filtrage à partir des libellés descriptifs
    if config["types_rtm_a_garder"] is not None:
        a_garder = config["types_rtm_a_garder"]
        masque = bdrtm["_type_final"].isin(a_garder)
    else:
        masque = bdrtm["_type_final"].map(est_mouvement_de_terrain)

    bdrtm = bdrtm[masque.fillna(False)].copy()

    print(f"BD-RTM : {len(bdrtm)} mouvements de terrain conservés")

    correspondance = {"_type_final": "type_evenement"}

    correspondance = {"_type_final": "type_evenement"}
    if col.get("id"):
        correspondance[col["id"]] = "id_evenement"
    if col.get("date"):
        correspondance[col["date"]] = "date_evenement"
    elif col.get("an"):
        inconnu = pd.Series(np.nan, index=bdrtm.index)
        bdrtm["_date_finale"] = construire_date_evenement(
            bdrtm[col["an"]],
            bdrtm[col["mois"]] if col.get("mois") else inconnu,
            bdrtm[col["jour"]] if col.get("jour") else inconnu)
        correspondance["_date_finale"] = "date_evenement"
    return harmoniser_colonnes(bdrtm, "BD-RTM", correspondance)


# ====================================================================================
# B. IC : emprise, vallées, valeur à chaque événement, position dans la distribution
# ====================================================================================

def lire_raster(chemin_raster: str) -> tuple[np.ndarray, Affine, str | None]:
    """Lit la bande 1 d'un raster ; les pixels sans valeur deviennent NaN. Renvoie (grille, transform, crs)."""
    with rasterio.open(chemin_raster) as src:
        grille = src.read(1).astype("float64")
        if src.nodata is not None:
            grille[grille == src.nodata] = np.nan
        grille[~np.isfinite(grille)] = np.nan
        return grille, src.transform, (src.crs.to_string() if src.crs else None)


def limites_grille(grille: np.ndarray, transform: Affine) -> tuple:
    """(xmin, ymin, xmax, ymax) de la grille."""
    n_lignes, n_colonnes = grille.shape
    return (transform.c, transform.f + transform.e * n_lignes,
            transform.c + transform.a * n_colonnes, transform.f)


def pixels_des_evenements(inventaire: gpd.GeoDataFrame, grille: np.ndarray,
                          transform: Affine) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lignes, colonnes, dans_grille) du pixel de chaque événement. Raster orienté nord en haut."""
    colonnes = np.floor((inventaire.geometry.x.to_numpy() - transform.c) / transform.a).astype(int)
    lignes = np.floor((inventaire.geometry.y.to_numpy() - transform.f) / transform.e).astype(int)
    dans = (lignes >= 0) & (lignes < grille.shape[0]) & (colonnes >= 0) & (colonnes < grille.shape[1])
    return lignes, colonnes, dans


def identifier_vallees(grille_ic: np.ndarray, noms_vallees: list,
                       n_vallees: int = 2) -> tuple[np.ndarray, dict]:
    """Découpe l'emprise de l'IC en vallées, sans fichier de bassins.

    Les `n_vallees` plus grandes zones de pixels valides sont les vallées (numérotées d'ouest en est,
    nommées dans l'ordre de `noms_vallees`) ; un petit îlot valide prend la vallée la plus proche.
    Renvoie (grille d'identifiants, 0 = hors emprise ; dict id -> nom).
    """
    valide = np.isfinite(grille_ic)
    if not valide.any():
        raise ValueError("Le raster d'IC ne contient aucune valeur.")
    zones, n_zones = ndi.label(valide, structure=np.ones((3, 3)))
    tailles = ndi.sum(valide, zones, index=np.arange(1, n_zones + 1))
    grandes = list(np.argsort(tailles)[::-1][:n_vallees] + 1)
    # chaque pixel valide prend la vallée (grande zone) la plus proche
    _, (idx_l, idx_c) = ndi.distance_transform_edt(~np.isin(zones, grandes), return_indices=True)
    plus_proche = zones[idx_l, idx_c]
    etiquettes = np.where(valide, plus_proche, 0)
    ouest_est = sorted(grandes, key=lambda z: np.nonzero(etiquettes == z)[1].mean())
    grille_vallees = np.zeros(grille_ic.shape, dtype=np.int32)
    noms = {}
    for k, zone in enumerate(ouest_est, start=1):
        grille_vallees[etiquettes == zone] = k
        if len(ouest_est) == 1:
            noms[k] = "bassin"
        elif len(ouest_est) == len(noms_vallees):
            noms[k] = noms_vallees[k - 1]
        else:
            noms[k] = f"vallee_{k}"
    return grille_vallees, noms


def affecter_vallee_par_ic(inventaire: gpd.GeoDataFrame, grille_vallees: np.ndarray,
                           noms_vallees: dict, transform: Affine) -> gpd.GeoDataFrame:
    """Ne garde que les événements situés sur un pixel valide de l'IC et ajoute id_vallee et vallee."""
    lignes, colonnes, dans = pixels_des_evenements(inventaire, grille_vallees, transform)
    id_vallee = np.zeros(len(inventaire), dtype=int)
    id_vallee[dans] = grille_vallees[lignes[dans], colonnes[dans]]
    resultat = inventaire[id_vallee > 0].copy()
    resultat["id_vallee"] = id_vallee[id_vallee > 0]
    resultat["vallee"] = resultat["id_vallee"].map(noms_vallees)
    return resultat.reset_index(drop=True)


def extraire_valeurs_ic_par_vallee(grille_ic: np.ndarray, grille_vallees: np.ndarray) -> dict:
    """Valeurs d'IC (triées) de tous les pixels de chaque vallée : {id_vallee: np.ndarray}."""
    return {int(i): np.sort(grille_ic[(grille_vallees == i) & np.isfinite(grille_ic)])
            for i in np.unique(grille_vallees[grille_vallees > 0])}


def extraire_ic_aux_evenements(inventaire: gpd.GeoDataFrame, grille_ic: np.ndarray, transform: Affine,
                               rayon_m: float = 50.0, methode: str = "max") -> np.ndarray:
    """IC de chaque événement : pixel du point (rayon 0) ou max/moyenne/médiane des pixels du disque."""
    if methode not in ("max", "moyenne", "mediane"):
        raise ValueError("methode doit valoir 'max', 'moyenne' ou 'mediane'.")
    resume = {"max": np.nanmax, "moyenne": np.nanmean, "mediane": np.nanmedian}[methode]
    ic_evenements = np.full(len(inventaire), np.nan)
    n_lignes, n_colonnes = grille_ic.shape
    pas_x, pas_y = transform.a, -transform.e
    x = inventaire.geometry.x.to_numpy()
    y = inventaire.geometry.y.to_numpy()
    lignes, colonnes, dans = pixels_des_evenements(inventaire, grille_ic, transform)
    demi = int(np.ceil(rayon_m / min(pas_x, pas_y)))
    for k in range(len(inventaire)):
        if not dans[k]:
            continue
        l0, c0 = lignes[k], colonnes[k]
        if rayon_m <= 0:
            ic_evenements[k] = grille_ic[l0, c0]
            continue
        l_min, l_max = max(l0 - demi, 0), min(l0 + demi, n_lignes - 1)
        c_min, c_max = max(c0 - demi, 0), min(c0 + demi, n_colonnes - 1)
        fenetre = grille_ic[l_min:l_max + 1, c_min:c_max + 1]
        centres_x = transform.c + (np.arange(c_min, c_max + 1) + 0.5) * pas_x
        centres_y = transform.f - (np.arange(l_min, l_max + 1) + 0.5) * pas_y
        dist = np.hypot(centres_x[None, :] - x[k], centres_y[:, None] - y[k])
        valeurs = fenetre[(dist <= rayon_m + 1e-6) & np.isfinite(fenetre)]
        if valeurs.size == 0:
            valeurs = np.array([grille_ic[l0, c0]])
        if np.isfinite(valeurs).any():
            ic_evenements[k] = resume(valeurs)
    return ic_evenements


def ajouter_ic_et_percentile(inventaire: gpd.GeoDataFrame, grille_ic: np.ndarray, transform: Affine,
                             valeurs_ic_par_vallee: dict, rayon_m: float = 50.0,
                             methode: str = "max") -> gpd.GeoDataFrame:
    """Ajoute ic et percentile_ic (rang de l'événement, en %, dans la distribution de IC de sa vallée)."""
    resultat = inventaire.copy()
    resultat["ic"] = extraire_ic_aux_evenements(resultat, grille_ic, transform, rayon_m, methode)
    resultat["percentile_ic"] = np.nan
    for id_vallee, valeurs in valeurs_ic_par_vallee.items():
        valeurs = np.sort(valeurs[np.isfinite(valeurs)])
        masque = (resultat["id_vallee"] == id_vallee) & resultat["ic"].notna()
        if valeurs.size == 0 or not masque.any():
            continue
        rangs = np.searchsorted(valeurs, resultat.loc[masque, "ic"].to_numpy(), side="right")
        resultat.loc[masque, "percentile_ic"] = rangs * 100.0 / valeurs.size
    return resultat


def tracer_histogrammes_ic(inventaire: gpd.GeoDataFrame, valeurs_ic_par_vallee: dict, noms_vallees: dict,
                           seuils: dict, chemin_sortie: str, n_classes: int = 40) -> Figure:
    """Une figure par vallée : IC de tous les pixels (gris) et IC des événements empilés par type."""
    ids = sorted(valeurs_ic_par_vallee)
    figure, axes = plt.subplots(len(ids), 1, figsize=(8, 4 * len(ids)), squeeze=False)
    for axe, id_vallee in zip(axes[:, 0], ids):
        valeurs = valeurs_ic_par_vallee[id_vallee]
        bornes = np.histogram_bin_edges(valeurs, bins=n_classes)
        axe.hist(valeurs, bins=bornes, density=True, color="lightgrey", label="Tous les pixels (densité)")
        axe.axvline(seuils[id_vallee], color="red", linestyle="--", label="Seuil « bien connecté »")
        axe.set_xlabel("Indice de connectivité IC")
        axe.set_ylabel("Densité (pixels)")
        axe.set_title(f"Vallée : {noms_vallees[id_vallee]}")
        evenements = inventaire[(inventaire["id_vallee"] == id_vallee) & inventaire["ic"].notna()]
        axe_evt = axe.twinx()
        axe_evt.set_ylabel("Nombre d'événements")
        types = sorted(evenements["type_evenement"].unique())
        if types:
            axe_evt.hist([evenements.loc[evenements["type_evenement"] == t, "ic"] for t in types],
                         bins=bornes, stacked=True, label=types, alpha=0.8)
        poignees = axe.get_legend_handles_labels()[0] + axe_evt.get_legend_handles_labels()[0]
        etiquettes = axe.get_legend_handles_labels()[1] + axe_evt.get_legend_handles_labels()[1]
        axe.legend(poignees, etiquettes, loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(chemin_sortie, dpi=200)
    return figure


# ====================================================================================
# C. Part des événements bien connectés
# ====================================================================================

def definir_seuil_bien_connecte(valeurs_ic: np.ndarray, percentile_seuil: float = 80.0) -> float:
    """Valeur d'IC correspondant au percentile choisi."""
    if not 0.0 <= percentile_seuil <= 100.0:
        raise ValueError("percentile_seuil doit être compris entre 0 et 100.")
    valeurs = np.asarray(valeurs_ic, dtype="float64")
    valeurs = valeurs[np.isfinite(valeurs)]
    if valeurs.size == 0:
        raise ValueError("Aucune valeur d'IC valide.")
    return float(np.percentile(valeurs, percentile_seuil))


def marquer_bien_connectes(inventaire: gpd.GeoDataFrame, percentile_seuil: float = 80.0) -> gpd.GeoDataFrame:
    """Ajoute bien_connecte (1 si le percentile d'IC de l'événement est >= au seuil, sinon 0)."""
    resultat = inventaire.copy()
    resultat["bien_connecte"] = (resultat["percentile_ic"] >= percentile_seuil - 1e-9).astype(int)
    return resultat


def calculer_part_evenements_bien_connectes(inventaire: gpd.GeoDataFrame) -> pd.DataFrame:
    """Par vallée et type d'événement : n_evenements, n_bien_connectes, part_bien_connectes."""
    evaluables = inventaire.dropna(subset=["percentile_ic"])
    parts = (evaluables.groupby(["vallee", "type_evenement"])["bien_connecte"]
             .agg(n_evenements="size", n_bien_connectes="sum").reset_index())
    parts["n_bien_connectes"] = parts["n_bien_connectes"].astype(int)
    parts["part_bien_connectes"] = parts["n_bien_connectes"] / parts["n_evenements"]
    return parts


# ====================================================================================
# D. Dépressions (SG1) et sources déconnectées
# ====================================================================================

def charger_depressions(chemin_depressions: str) -> gpd.GeoDataFrame:
    """Dépressions du SG1 : colonnes id_depression (entier > 0, unique), volume_m3 et geometry."""
    depressions = gpd.read_file(chemin_depressions)
    if "id_dep" in depressions.columns:               # shapefile : noms limités à 10 caractères
        depressions = depressions.rename(columns={"id_dep": "id_depression"})
    manquantes = {"id_depression", "volume_m3"} - set(depressions.columns)
    if manquantes:
        raise KeyError(f"Colonnes absentes du fichier des dépressions : {sorted(manquantes)}")
    depressions["id_depression"] = depressions["id_depression"].astype(int)
    if depressions["id_depression"].duplicated().any() or (depressions["id_depression"] <= 0).any():
        raise ValueError("id_depression doit être unique et strictement positif.")
    return depressions[["id_depression", "volume_m3", "geometry"]].reset_index(drop=True)


def rasteriser_depressions(depressions: gpd.GeoDataFrame, chemin_mnt_corrige: str) -> tuple[np.ndarray, Affine]:
    """Grille entière (forme du MNT) : id_depression sur les pixels de chaque dépression, 0 ailleurs."""
    with rasterio.open(chemin_mnt_corrige) as src:
        forme, transform = (src.height, src.width), src.transform
    formes = [(g, int(i)) for g, i in zip(depressions.geometry, depressions["id_depression"])]
    return rasterize(formes, out_shape=forme, transform=transform, fill=0, dtype="int32"), transform


def calculer_flow_object(chemin_mnt_corrige: str) -> tt.FlowObject:
    """Écoulement D8 du MNT corrigé (mêmes réglages que le SG2 : sinks traités par creusement)."""
    return tt.FlowObject(tt.read_tif(chemin_mnt_corrige), sink_resolution="carve")


def calculer_zones_deconnectees(flow: tt.FlowObject, depressions: np.ndarray) -> np.ndarray:
    """Grille entière : id de la dépression vers laquelle le pixel s'écoule, 0 si aucune."""
    if depressions.shape != tuple(flow.shape):
        raise ValueError("La grille des dépressions n'a pas la même forme que le MNT.")
    zones_par_depression = {}
    for id_dep in np.unique(depressions[depressions > 0]):
        graines = flow.grid(depressions == id_dep, dtype=bool)
        zones_par_depression[int(id_dep)] = np.asarray(flow.dependencemap(graines), dtype=bool)
    zones = np.zeros(depressions.shape, dtype=np.int32)
    for id_dep in sorted(zones_par_depression, key=lambda i: -zones_par_depression[i].sum()):
        zones[zones_par_depression[id_dep]] = id_dep   # dépressions emboîtées : la plus petite l'emporte
    return zones


def vectoriser_zones_deconnectees(zones: np.ndarray, transform: Affine, crs: str = "EPSG:2154") -> gpd.GeoDataFrame:
    """Polygones (un par dépression) des zones déconnectées."""
    grille = zones.astype("int32")
    objets = [{"id_depression": int(v), "geometry": shape(g)} for g, v in shapes(grille, mask=grille > 0, transform=transform)]
    if not objets:
        return gpd.GeoDataFrame({"id_depression": []}, geometry=[], crs=crs)
    return gpd.GeoDataFrame(objets, geometry="geometry", crs=crs).dissolve(by="id_depression").reset_index()


def lister_evenements_deconnectes(inventaire: gpd.GeoDataFrame, zones: np.ndarray,
                                  transform: Affine) -> gpd.GeoDataFrame:
    """Événements situés dans une zone déconnectée, avec id_depression."""
    lignes, colonnes, dans = pixels_des_evenements(inventaire, zones, transform)
    id_depression = np.zeros(len(inventaire), dtype=int)
    id_depression[dans] = zones[lignes[dans], colonnes[dans]]
    deconnectes = inventaire[id_depression > 0].copy()
    deconnectes["id_depression"] = id_depression[id_depression > 0]
    return deconnectes


# ====================================================================================
# E. Courbe de reconnexion, cartes, fichiers
# ====================================================================================

def calculer_courbe_reconnexion(evenements_deconnectes: gpd.GeoDataFrame,
                                depressions: gpd.GeoDataFrame) -> pd.DataFrame:
    """Dépressions comblées de la plus petite à la plus grande : volume cumulé, événements reconnectés."""
    n_par_depression = evenements_deconnectes["id_depression"].value_counts()
    ordre = depressions.sort_values(["volume_m3", "id_depression"]).reset_index(drop=True)
    n_evenements = ordre["id_depression"].map(n_par_depression).fillna(0).astype(int)
    return pd.DataFrame({"volume_cumule_m3": ordre["volume_m3"].cumsum(),
                         "n_evenements_reconnectes": n_evenements.cumsum()})


def tracer_courbe_reconnexion(courbe: pd.DataFrame, chemin_sortie: str) -> Figure:
    """Courbe en escalier : événements reconnectés selon le volume comblé."""
    volumes = np.concatenate([[0.0], courbe["volume_cumule_m3"].to_numpy()])
    nombres = np.concatenate([[0], courbe["n_evenements_reconnectes"].to_numpy()])
    figure, axe = plt.subplots(figsize=(7, 4.5))
    axe.step(volumes, nombres, where="post", color="tab:blue")
    axe.set_xlabel("Volume de sédiments cumulé à combler (m³)")
    axe.set_ylabel("Nombre d'événements reconnectés")
    axe.set_title("Courbe de reconnexion")
    axe.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(chemin_sortie, dpi=200)
    return figure


def _fond_de_carte(axe, grille: np.ndarray, transform: Affine, cmap: str, etiquette: str) -> None:
    xmin, ymin, xmax, ymax = limites_grille(grille, transform)
    image = axe.imshow(grille, extent=(xmin, xmax, ymin, ymax), cmap=cmap, origin="upper")
    axe.figure.colorbar(image, ax=axe, shrink=0.7, label=etiquette)
    axe.set_xlabel("X Lambert 93 (m)")
    axe.set_ylabel("Y Lambert 93 (m)")
    axe.set_aspect("equal")
    axe.ticklabel_format(useOffset=False, style="plain")


def cartographier_depressions(depressions: gpd.GeoDataFrame, grille_mnt: np.ndarray,
                              transform: Affine, chemin_sortie: str) -> Figure:
    """Carte des dépressions fermées du SG1 sur le MNT corrigé (étiquette : numéro et volume)."""
    figure, axe = plt.subplots(figsize=(8, 8))
    _fond_de_carte(axe, grille_mnt, transform, "terrain", "Altitude (m)")
    if len(depressions) > 0:
        depressions.plot(ax=axe, facecolor="tab:red", edgecolor="black", alpha=0.7)
        for _, d in depressions.iterrows():
            axe.annotate(f"{d['id_depression']} ({d['volume_m3']:.0f} m³)", (d.geometry.centroid.x, d.geometry.centroid.y),
                         fontsize=7, ha="center", va="bottom")
    axe.set_title("Dépressions fermées du MNT (SG1)")
    figure.tight_layout()
    figure.savefig(chemin_sortie, dpi=200)
    return figure


def cartographier_evenements(inventaire: gpd.GeoDataFrame, grille_ic: np.ndarray, transform: Affine,
                             chemin_sortie: str) -> Figure:
    """Carte des événements de l'inventaire harmonisé, par type, sur l'IC."""
    figure, axe = plt.subplots(figsize=(8, 8))
    _fond_de_carte(axe, grille_ic, transform, "viridis", "IC")
    couleurs = plt.get_cmap("tab10")
    for k, (type_evenement, groupe) in enumerate(inventaire.groupby("type_evenement")):
        groupe.plot(ax=axe, color=couleurs(k % 10), edgecolor="white", linewidth=0.5, markersize=25,
                    label=f"{type_evenement} ({len(groupe)})")
    axe.legend(title="Type d'événement", loc="best", fontsize=8)
    axe.set_title("Mouvements de terrain de l'inventaire harmonisé")
    figure.tight_layout()
    figure.savefig(chemin_sortie, dpi=200)
    return figure


def cartographier_globale(inventaire: gpd.GeoDataFrame, depressions: gpd.GeoDataFrame, zones: gpd.GeoDataFrame,
                          evenements_deconnectes: gpd.GeoDataFrame, grille_ic: np.ndarray, transform: Affine,
                          chemin_sortie: str) -> Figure:
    """Carte globale : IC, zones déconnectées, dépressions, événements (cerclés de noir si déconnectés)."""
    figure, axe = plt.subplots(figsize=(9, 9))
    _fond_de_carte(axe, grille_ic, transform, "Greys", "IC")
    if len(zones) > 0:
        zones.plot(ax=axe, color="tab:red", alpha=0.4)
    if len(depressions) > 0:
        depressions.plot(ax=axe, facecolor="none", edgecolor="tab:red", linewidth=1.5)
    couleurs = plt.get_cmap("tab10")
    poignees = [Patch(facecolor="tab:red", alpha=0.4, label="Zone déconnectée"),
                Patch(facecolor="none", edgecolor="tab:red", label="Dépression fermée")]
    for k, (type_evenement, groupe) in enumerate(inventaire.groupby("type_evenement")):
        groupe.plot(ax=axe, color=couleurs(k % 10), markersize=25)
        poignees.append(Line2D([], [], marker="o", color=couleurs(k % 10), linestyle="",
                               label=f"{type_evenement} ({len(groupe)})"))
    if len(evenements_deconnectes) > 0:
        evenements_deconnectes.plot(ax=axe, facecolor="none", edgecolor="black", markersize=90, linewidth=1.5)
        poignees.append(Line2D([], [], marker="o", markerfacecolor="none", color="black", linestyle="",
                               label=f"Événement déconnecté ({len(evenements_deconnectes)})"))
    axe.legend(handles=poignees, loc="best", fontsize=8)
    axe.set_title("Carte globale : événements, dépressions et zones déconnectées")
    figure.tight_layout()
    figure.savefig(chemin_sortie, dpi=200)
    return figure


def enregistrer_inventaire(inventaire: gpd.GeoDataFrame, chemin_sortie: str) -> None:
    """Écrit un shapefile (noms de champs <= 10 caractères, valeurs manquantes numériques = -9999)."""
    noms_courts = {"id_evenement": "id_evt", "type_evenement": "type_evt", "date_evenement": "date_evt",
                   "percentile_ic": "pct_ic", "bien_connecte": "bien_conn", "id_depression": "id_dep"}
    sortie = inventaire.rename(columns=noms_courts).copy()
    if "date_evt" in sortie.columns:
        sortie["date_evt"] = sortie["date_evt"].dt.strftime("%Y-%m-%d").fillna("")
    for colonne in ("volume_m3", "ic", "pct_ic"):
        if colonne in sortie.columns:
            sortie[colonne] = sortie[colonne].fillna(-9999.0)
    Path(chemin_sortie).parent.mkdir(parents=True, exist_ok=True)
    sortie.to_file(chemin_sortie, driver="ESRI Shapefile", encoding="utf-8")


# ====================================================================================
# Programme principal
# ====================================================================================

def recaler_evenements_sur_raster(inventaire: gpd.GeoDataFrame, limites_raster: tuple) -> gpd.GeoDataFrame:
    """Données fausses uniquement : étire l'emprise des événements sur celle du raster (sans sens géographique)."""
    x0, y0, x1, y1 = inventaire.total_bounds
    rx0, ry0, rx1, ry1 = limites_raster
    sx = (rx1 - rx0) / (x1 - x0) if x1 > x0 else 1.0
    sy = (ry1 - ry0) / (y1 - y0) if y1 > y0 else 1.0
    matrice = [sx, 0, 0, sy, rx0 - x0 * sx, ry0 - y0 * sy]
    recale = inventaire.copy()
    recale["geometry"] = inventaire.geometry.apply(lambda g: affine_transform(g, matrice))
    return recale


def main(config: dict) -> dict:
    dossier_sg1 = resoudre_chemin(config["dossier_sg1"])
    dossier_sg2 = resoudre_chemin(config["dossier_sg2"])
    sortie = Path(config["dossier_sortie"])
    chemin_mnt = str(dossier_sg1 / config["fichier_mnt"])
    chemin_depressions = str(dossier_sg1 / config["fichier_depressions"])
    chemin_ic = str(dossier_sg2 / config["fichier_ic"])
    for chemin in (chemin_mnt, chemin_depressions, chemin_ic):
        if not Path(chemin).exists():
            raise FileNotFoundError(f"Fichier introuvable : {chemin}")

    # --- A. Les deux inventaires, harmonisés, sans doublons
    bdmvt = charger_inventaire_bdmvt(config)
    onf = charger_inventaire_onf(config)
    types_connus = pd.concat([bdmvt["type_evenement"], onf["type_evenement"]]).dropna().astype(str).unique()
    categories = config["correspondance_types"] or {t: categoriser_type(t) for t in types_connus}
    print("Catégories :", {t: categories.get(t, "autre") for t in sorted(types_connus)})
    bdmvt, onf = harmoniser_categories(bdmvt, categories), harmoniser_categories(onf, categories)
    paires = detecter_doublons(bdmvt, onf, config["distance_doublon_m"], config["ecart_doublon_jours"])
    inventaire = fusionner_inventaires(bdmvt, onf, paires)
    print(f"A. {len(bdmvt)} (BDMvt) + {len(onf)} (ONF) événements, {len(paires)} doublons, "
          f"{len(inventaire)} événements au total")

    # --- Emprise : lue dans l'IC (pas de bassins versants)
    grille_ic, transform, crs_ic = lire_raster(chemin_ic)
    if crs_ic and inventaire.crs and inventaire.crs != crs_ic:
        inventaire = inventaire.to_crs(crs_ic)
    grille_vallees, noms_vallees = identifier_vallees(grille_ic, config["noms_vallees"], config["n_vallees"])
    n_dans = len(affecter_vallee_par_ic(inventaire, grille_vallees, noms_vallees, transform))
    mode_faux = config["mode_donnees_fausses"]
    if mode_faux is None:
        mode_faux = n_dans == 0
    if mode_faux:
        print("ATTENTION : aucun événement ne tombe sur l'IC (données fausses). Les événements sont étirés "
              "sur l'emprise du raster : RÉSULTATS SANS SENS GÉOGRAPHIQUE, test du code uniquement.")
        inventaire = recaler_evenements_sur_raster(inventaire, limites_grille(grille_ic, transform))
        sortie = sortie.with_name(sortie.name + "_TEST_donnees_fausses")
    elif n_dans == 0:
        raise ValueError("Aucun événement sur un pixel valide de l'IC : vérifier le système de coordonnées "
                         f"(IC : {crs_ic}) et l'emprise du raster d'IC.")
    inventaire = affecter_vallee_par_ic(inventaire, grille_vallees, noms_vallees, transform)
    print(f"Vallées lues dans l'IC : {noms_vallees} | {len(inventaire)} événements dans l'emprise de l'IC")
    sortie.mkdir(parents=True, exist_ok=True)

    # --- B. IC à chaque événement, position dans la distribution, histogrammes
    valeurs_par_vallee = extraire_valeurs_ic_par_vallee(grille_ic, grille_vallees)
    inventaire = ajouter_ic_et_percentile(inventaire, grille_ic, transform, valeurs_par_vallee,
                                          config["rayon_ic_m"], config["methode_ic"])
    seuils = {i: definir_seuil_bien_connecte(v, config["percentile_seuil"]) for i, v in valeurs_par_vallee.items()}
    figure = tracer_histogrammes_ic(inventaire, valeurs_par_vallee, noms_vallees, seuils,
                                    str(sortie / "histogrammes_ic.png"))
    plt.close(figure)
    print(f"B. IC extrait pour {int(inventaire['ic'].notna().sum())} événements sur {len(inventaire)}")

    # --- C. Part des événements bien connectés, par type et par vallée
    inventaire = marquer_bien_connectes(inventaire, config["percentile_seuil"])
    parts = calculer_part_evenements_bien_connectes(inventaire)
    parts.to_csv(sortie / "parts_bien_connectes.csv", sep=";", decimal=".", index=False, encoding="utf-8")
    print("C. Parts bien connectées :\n", parts.to_string(index=False))

    # --- D. Dépressions du SG1, zones déconnectées, événements déconnectés
    depressions = charger_depressions(chemin_depressions)
    grille_depressions, transform_mnt = rasteriser_depressions(depressions, chemin_mnt)
    zones = calculer_zones_deconnectees(calculer_flow_object(chemin_mnt), grille_depressions)
    zones_vecteur = vectoriser_zones_deconnectees(zones, transform_mnt, crs=inventaire.crs)
    deconnectes = lister_evenements_deconnectes(inventaire, zones, transform_mnt)
    print(f"D. {len(deconnectes)} événements déconnectés ({len(depressions)} dépressions)")

    # --- E. Courbe de reconnexion, cartes et fichiers finaux
    courbe = calculer_courbe_reconnexion(deconnectes, depressions)
    courbe.to_csv(sortie / "courbe_reconnexion.csv", sep=";", decimal=".", index=False, encoding="utf-8")
    grille_mnt, _, _ = lire_raster(chemin_mnt)
    for figure in (tracer_courbe_reconnexion(courbe, str(sortie / "courbe_reconnexion.png")),
                   cartographier_depressions(depressions, grille_mnt, transform_mnt, str(sortie / "carte_depressions.png")),
                   cartographier_evenements(inventaire, grille_ic, transform, str(sortie / "carte_evenements.png")),
                   cartographier_globale(inventaire, depressions, zones_vecteur, deconnectes, grille_ic, transform,
                                         str(sortie / "carte_globale.png"))):
        plt.close(figure)
    enregistrer_inventaire(inventaire, str(sortie / "inventaire_harmonise.shp"))
    deconnectes_csv = pd.DataFrame(deconnectes.drop(columns="geometry"))
    deconnectes_csv.to_csv(sortie / "evenements_deconnectes.csv", sep=";", decimal=".", index=False, encoding="utf-8")
    if len(deconnectes) > 0:
        enregistrer_inventaire(deconnectes, str(sortie / "evenements_deconnectes.shp"))
    print(f"E. Résultats écrits dans {sortie}")
    return {"inventaire": inventaire, "parts": parts, "deconnectes": deconnectes, "courbe": courbe,
            "noms_vallees": noms_vallees, "sortie": sortie}


# ====================================================================================
# Test sur fichiers synthétiques (résultats connus sans ordinateur)
# ====================================================================================

def tester_sur_donnees_synthetiques(dossier: str = "donnees_test") -> None:
    warnings.filterwarnings("ignore")
    D = Path(dossier)
    (D / "onf").mkdir(parents=True, exist_ok=True)
    X0, Y0, RES, N, CRS = 400000.0, 6240000.0, 5.0, 10, "EPSG:2154"

    def centre(i, j, dx=0.0, dy=0.0):
        return X0 + RES * j + RES / 2 + dx, Y0 - RES * i - RES / 2 + dy

    def ecrire_tif(chemin, tableau):
        with rasterio.open(chemin, "w", driver="GTiff", height=N, width=N, count=1, dtype="float32", crs=CRS,
                           transform=from_origin(X0, Y0, RES, RES), nodata=-9999) as f:
            f.write(np.nan_to_num(tableau, nan=-9999).astype("float32"), 1)

    # MNT : vallée en V (thalweg colonne 4), deux cuvettes d'un pixel : (3,1) à 110 m et (6,8) à 120 m
    mnt = np.array([[100 + 10 * abs(j - 4) + 2 * (9 - i) for j in range(N)] for i in range(N)], float)
    mnt[3, 1], mnt[6, 8] = 110, 120
    ecrire_tif(D / "mnt_corrige.tif", mnt)
    gpd.GeoDataFrame({"id_dep": [1, 2], "volume_m3": [500.0, 350.0]},
                     geometry=[box(X0 + 5, Y0 - 20, X0 + 10, Y0 - 15), box(X0 + 40, Y0 - 35, X0 + 45, Y0 - 30)],
                     crs=CRS).to_file(D / "depressions.shp")
    # IC : colonne 5 sans valeur -> deux vallées. Ouest (col 0-4) : IC=(k-25)/10, k=5i+j (50 pixels)
    #      Est (col 6-9) : IC=(k-20)/5, k=4i+(j-6) (40 pixels)
    ic = np.full((N, N), np.nan)
    for i in range(N):
        for j in range(N):
            if j < 5:
                ic[i, j] = (5 * i + j - 25) / 10
            elif j > 5:
                ic[i, j] = (4 * i + (j - 6) - 20) / 5
    ecrire_tif(D / "ic.tif", ic)

    A = [("A1", "Glissement", "2020-05-10", centre(7, 3)), ("A2", "Eboulement", "2018-03-01", centre(9, 2)),
         ("A3", "Tassement", "2019-07-15", centre(1, 0)), ("A4", "Coulée", "2021-01-20", centre(6, 8)),
         ("A5", "Eboulement", "", centre(0, 9)), ("A6", "Glissement", "2017-09-01", centre(3, 1)),
         ("A7", "Glissement", "2016-01-01", centre(4, 5)),          # sur la colonne sans IC : écarté
         ("A8", "Glissement", "2016-01-01", (X0 + 1000, Y0))]       # hors raster : écarté
    pd.DataFrame([dict(identifiant=a, type_mouvement=t, date_debut=d, x_l93=p[0], y_l93=p[1])
                  for a, t, d, p in A]).to_csv(D / "bdmvt_test.csv", sep=";", index=False, encoding="utf-8")
    B = [("B1", "Glissement", 2020, 6, 20, centre(7, 3, 0, 5)),     # doublon de A1
         ("B2", "Eboulement", 2023, 4, 2, centre(9, 2, 0, 5)),      # même endroit que A2, 5 ans après : gardé
         ("B3", "Eboulement", 2022, 2, 2, centre(0, 9, 0, -5)),     # doublon de A5 (date de A5 inconnue)
         ("B4", "Lave torrentielle", 2022, 8, 12, centre(9, 6)),
         ("B5", "Crue torrentielle", 2019, 10, 1, centre(5, 4)),    # filtré
         ("B6", "Avalanche", 2018, 2, 2, centre(2, 7)),             # filtré
         ("B7", "Glissement", 2019, 7, 20, centre(5, 0))]           # à 20 m de A3 : pas un doublon
    for nom, lot in (("onf_1.shp", B[:3]), ("onf_2.shp", B[3:] + B[:1])):  # B1 est dans les deux fichiers
        gpd.GeoDataFrame([dict(id_rtm=b[0], phenomene=b[1], an_evt=b[2], mois_evt=b[3], jour_evt=b[4])
                          for b in lot], geometry=[Point(b[5]) for b in lot], crs=CRS).to_file(D / "onf" / nom)

    config = dict(CONFIG, dossier_sg1=str(D), dossier_sg2=str(D), dossier_sortie=str(D / "sorties"),
                  fichier_bdmvt=str(D / "bdmvt_test.csv"), dossier_onf_shp=str(D / "onf"),
                  noms_vallees=["Ouest", "Est"], distance_doublon_m=10.0, rayon_ic_m=0.0,
                  mode_donnees_fausses=False)
    res = main(config)
    inv = res["inventaire"].set_index("id_evenement")
    assert len(inv) == 9, len(inv)
    assert not {"BDMvt_A7", "BDMvt_A8", "BD-RTM_B5", "BD-RTM_B6", "BD-RTM_B1", "BD-RTM_B3"} & set(inv.index)
    assert res["noms_vallees"] == {1: "Ouest", 2: "Est"}
    # percentile attendu = (rang + 1) / nombre de pixels de la vallée
    attendu = {"BDMvt_A1": ("Ouest", 38, 50), "BDMvt_A2": ("Ouest", 47, 50), "BD-RTM_B2": ("Ouest", 42, 50),
               "BDMvt_A3": ("Ouest", 5, 50), "BDMvt_A6": ("Ouest", 16, 50), "BD-RTM_B7": ("Ouest", 25, 50),
               "BDMvt_A4": ("Est", 26, 40), "BDMvt_A5": ("Est", 3, 40), "BD-RTM_B4": ("Est", 36, 40)}
    for identifiant, (vallee, rang, n) in attendu.items():
        assert inv.loc[identifiant, "vallee"] == vallee, identifiant
        assert abs(inv.loc[identifiant, "percentile_ic"] - (rang + 1) * 100 / n) < 1e-9, identifiant
    parts = res["parts"].set_index(["vallee", "type_evenement"])
    attendu_parts = {("Ouest", "glissement"): (3, 0), ("Ouest", "chute"): (2, 2), ("Ouest", "deformation_lente"): (1, 0),
                     ("Est", "chute"): (1, 0), ("Est", "ecoulement_torrentiel"): (2, 1)}
    assert len(parts) == 5
    for cle, (n, nb) in attendu_parts.items():
        assert parts.loc[cle, "n_evenements"] == n and parts.loc[cle, "n_bien_connectes"] == nb, cle
    assert dict(zip(res["deconnectes"].id_evenement, res["deconnectes"].id_depression)) == {"BDMvt_A6": 1, "BDMvt_A4": 2}
    assert res["courbe"].values.tolist() == [[350.0, 1], [850.0, 2]]
    for f in ("histogrammes_ic.png", "carte_depressions.png", "carte_evenements.png", "carte_globale.png",
              "courbe_reconnexion.png", "inventaire_harmonise.shp", "evenements_deconnectes.csv"):
        assert (res["sortie"] / f).exists(), f
    print("\nTOUS LES TESTS SONT PASSÉS")


# ====================================================================================
# Configuration
# ====================================================================================

CONFIG = {
    # --- Fichiers reçus des sous-groupes ---
    "dossier_sg1": r"H:\TD_info\Connectivite\Connectivite\donnees_fausses\sorties_SG1",
    "dossier_sg2": r"H:\TD_info\Connectivite\Connectivite\donnees_fausses\sorties_SG2",
    "fichier_mnt": "mnt_corrige.tif",            # SG1
    "fichier_depressions": "depressions.shp",    # SG1
    "fichier_ic": "ic.tif",                      # SG2 : son emprise définit les deux vallées

    # --- Dossier où écrire les résultats du SG3 ---
    "dossier_sortie": r"H:\TD_info\resultats_SG3",

    # --- Inventaires ---
    "dossier_bdmvt": r"H:\TD_info\Connectivite\Connectivite\donnees_fausses\sorties_SG1\Base de données Mouvements de terrain (BDMvt)",
    "dossier_onf_shp": r"H:\TD_info\Connectivite\Connectivite\donnees_fausses\sorties_SG1\ONF\BDRTM\evènements",

    # --- Vallées : lues dans l'IC. Noms dans l'ordre ouest -> est (Soule à l'ouest, Ossau à l'est) ---
    "noms_vallees": ["Haute-Soule", "Ossau"],
    "n_vallees": 2,

    # --- Détection automatique : laisser None, ou imposer une valeur pour la corriger ---
    "fichier_bdmvt": None,        # None : recherche de mvt_dptList_64.csv dans dossier_bdmvt
    "separateur_bdmvt": None,     # None : détecté ( ; , ou tabulation )
    "encodage_bdmvt": None,       # None : détecté ( utf-8 ou latin-1 )
    "colonnes_bdmvt": None,       # ou {"id": ..., "type": ..., "date": ..., "x": ..., "y": ..., "crs": "EPSG:2154"}
    "crs_onf_defaut": None,       # ou "EPSG:2154" : système des .shp de l'ONF sans .prj (None : deviné)
    "colonnes_bdrtm": None,       # ou {"id": ..., "type": ..., "date": ...}
    "types_rtm_a_garder": None,   # None : tous les types qui sont des mouvements de terrain
    "correspondance_types": None, # None : regroupement automatique par mots-clés

    # --- Données fausses : None = automatique (si aucun événement ne tombe sur l'IC, les événements
    # sont étirés sur le raster : résultats SANS SENS géographique). True : forcer ; False : interdire.
    "mode_donnees_fausses": None,

    # --- Paramètres de calcul (valeurs par défaut du contrat) ---
    "distance_doublon_m": 50.0,
    "ecart_doublon_jours": 365,
    "rayon_ic_m": 50.0,
    "methode_ic": "max",
    "percentile_seuil": 80.0,
}

# Mettre True pour lancer le test sur fichiers synthétiques au lieu du programme principal
LANCER_TEST_SYNTHETIQUE = False

if __name__ == "__main__":
    if LANCER_TEST_SYNTHETIQUE:
        tester_sur_donnees_synthetiques()
    else:
        main(CONFIG)