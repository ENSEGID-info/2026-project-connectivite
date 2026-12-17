#Léa

from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.merge import merge
from shapely.geometry import box
from scipy import ndimage
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.ops import unary_union
from heapq import heappush, heappop



#sélzctionnz les mnt format asc utiles puis les fusionne en format tif pour les charger après
def fusionner_mnt_bassin(
    dossier_contours,
    dossier_asc,
    sortie_tif,
    crs="EPSG:2154",
    marge_m=50.0,
):
    dossier_contours = Path(dossier_contours)
    dossier_asc = Path(dossier_asc)
    sortie_tif = Path(sortie_tif)

    shp = next(dossier_contours.glob("*.shp"))
    bassin = gpd.read_file(shp)

    if bassin.crs is None:
        bassin = bassin.set_crs(crs)
    else:
        bassin = bassin.to_crs(crs)

    geom_bassin = bassin.geometry.union_all()
    if marge_m and marge_m > 0:
        geom_bassin = geom_bassin.buffer(marge_m)

    dalles_ok = []
    nodata_val = None

    for f in sorted(dossier_asc.rglob("*.asc")):
        with rasterio.open(f) as src:
            if nodata_val is None and src.nodata is not None:
                nodata_val = src.nodata

            b = src.bounds
            crs_src = src.crs if src.crs is not None else crs
            emprise = gpd.GeoDataFrame(
                {"geometry": [box(b.left, b.bottom, b.right, b.top)]},
                crs=crs_src,
            )
            emprise = emprise.to_crs(crs)

            if emprise.geometry.iloc[0].intersects(geom_bassin):
                dalles_ok.append(f)

    print(f"Dalles retenues ({len(dalles_ok)}) :", [p.name for p in dalles_ok])

    if not dalles_ok:
        raise ValueError("Aucune dalle .asc ne touche le bassin versant.")

    if nodata_val is None:
        nodata_val = -9999.0

    srcs = [rasterio.open(f) for f in dalles_ok]
    try:
        mosaic, transform = merge(srcs, nodata=nodata_val)
        meta = srcs[0].meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": transform,
                "crs": crs,
                "nodata": nodata_val,
            }
        )

        sortie_tif.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(sortie_tif, "w", **meta) as dst:
            dst.write(mosaic)
    finally:
        for s in srcs:
            s.close()

    return sortie_tif



def chargemnt_identifie_et_comble_depressions(chemin_mnt,sortie_mnt,sortie_gpkg,profondeur_min=0.10,surface_min=25):
    # 1. CHARGEMENT DU MNT
    with rasterio.open(chemin_mnt) as src:

        mnt_ma = src.read(1, masked=True)
        mnt = mnt_ma.filled(np.nan).astype(np.float64)

        valid = (
            ~np.ma.getmaskarray(mnt_ma)
            & np.isfinite(mnt)
        )

        transform = src.transform
        crs = src.crs
        profile = src.profile.copy()

    if crs is None or not crs.is_projected:
        raise ValueError("Le MNT doit avoir un CRS projeté.")

    if not np.any(valid):
        raise ValueError("Aucune donnée valide dans le MNT.")

    lignes, colonnes = mnt.shape

    surface_pixel = abs(
        transform.a * transform.e
        - transform.b * transform.d
    )

    print("MNT chargé :", mnt.shape)
    print("Surface d'un pixel :", surface_pixel, "m²")

    
    # 2. INITIALISATION DU PRIORITY-FLOOD

    mnt_corrige = mnt.copy()
    visite = np.zeros(mnt.shape, dtype=bool)

    exutoires = np.zeros(mnt.shape, dtype=bool)

    exutoires[0, :] = True
    exutoires[-1, :] = True
    exutoires[:, 0] = True
    exutoires[:, -1] = True

    invalide = ~valid

    exutoires[1:, :] |= invalide[:-1, :]
    exutoires[:-1, :] |= invalide[1:, :]
    exutoires[:, 1:] |= invalide[:, :-1]
    exutoires[:, :-1] |= invalide[:, 1:]

    exutoires &= valid

    tas = []

    for i, j in np.argwhere(exutoires):

        visite[i, j] = True

        heappush(tas, (mnt[i, j], i, j))

    voisins = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1)
    ]

    print("Début du comblement des dépressions...")

   
    # 3. COMBLEMENT DES DEPRESSIONS
   

    while tas:

        altitude, i, j = heappop(tas)

        for di, dj in voisins:

            ni = i + di
            nj = j + dj

            if (
                0 <= ni < lignes
                and 0 <= nj < colonnes
                and valid[ni, nj]
                and not visite[ni, nj]
            ):

                visite[ni, nj] = True

                nouvelle_altitude = max(
                    mnt[ni, nj],
                    altitude
                )

                mnt_corrige[ni, nj] = nouvelle_altitude

                heappush(
                    tas,
                    (nouvelle_altitude, ni, nj)
                )

    if np.any(valid & ~visite):
        raise ValueError(
            "Certaines zones valides ne sont pas connectées "
            "aux exutoires. Vérifier les zones NoData."
        )

    print("Comblement terminé.")


    # 4. EXPORT DU MNT CORRIGE
    
    nodata_sortie = -9999.0

    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=nodata_sortie,
        compress="deflate"
    )

    mnt_export = np.where(
        valid,
        mnt_corrige,
        nodata_sortie
    ).astype(np.float32)

    with rasterio.open(sortie_mnt, "w", **profile) as dst:
        dst.write(mnt_export, 1)

    print("MNT corrigé enregistré.")

   
    # 5. CALCUL DE LA PROFONDEUR
   
    profondeur = np.zeros(mnt.shape, dtype=np.float64)

    profondeur[valid] = (
        mnt_corrige[valid] - mnt[valid]
    )

    masque = (
        valid
        & (profondeur > profondeur_min)
    )

   
    # 6. IDENTIFICATION DES ZONES
    

    structure = np.ones((3, 3), dtype=np.uint8)

    etiquettes, nombre = ndimage.label(
        masque,
        structure=structure
    )

    print("Nombre de zones détectées :", nombre)

    if nombre == 0:
        print("Aucune dépression détectée.")
        return mnt_corrige, None

   
    # 7. CALCUL VECTORISE DES SURFACES
    
    surfaces_pixels = np.bincount(
        etiquettes.ravel(),
        minlength=nombre + 1
    )

    surfaces = surfaces_pixels * surface_pixel

    
    # 8. CALCUL VECTORISE DES VOLUMES
   
    volumes_pixels = np.bincount(
        etiquettes.ravel(),
        weights=profondeur.ravel(),
        minlength=nombre + 1
    )

    volumes = volumes_pixels * surface_pixel

    
    # 9. FILTRAGE DES DEPRESSIONS
    
    ids = np.arange(1, nombre + 1)

    conserver = (
        (surfaces[1:] >= surface_min)
        & (volumes[1:] > 0)
    )

    ids_conserves = ids[conserver]

    print(
        "Nombre de dépressions conservées :",
        len(ids_conserves)
    )

    if len(ids_conserves) == 0:
        print("Aucune dépression ne dépasse les seuils.")
        return mnt_corrige, None

    
    # 10. RECODAGE DES ETIQUETTES
  
    table = np.zeros(nombre + 1, dtype=np.int32)

    table[ids_conserves] = np.arange(
        1,
        len(ids_conserves) + 1
    )

    etiquettes_filtrees = table[etiquettes]

    # 11. POLYGONISATION EN UNE SEULE OPERATION
   

    print("Polygonisation des dépressions...")

    geometries = {}
    for geom, valeur in shapes(
        etiquettes_filtrees,
        mask=etiquettes_filtrees > 0,
        transform=transform,
        connectivity=8
    ):

        identifiant = int(valeur)

        geometries.setdefault(
            identifiant, []
        ).append(shape(geom))

    print("Polygonisation terminée.")

    # 12. CREATION DE LA COUCHE VECTORIELLE
    
    from shapely.ops import unary_union

    resultats = []

    for identifiant in ids_conserves:

        identifiant = int(identifiant)

        geometrie = unary_union(
            geometries.get(int(table[identifiant]), [])
        )

        if geometrie.is_empty:
            continue

        resultats.append({
            "id_dep": identifiant,
            "surface_m2": float(surfaces[identifiant]),
            "volume_m3": float(volumes[identifiant]),
            "geometry": geometrie
        })

    gdf = gpd.GeoDataFrame(
        resultats,
        geometry="geometry",
        crs=crs
    )

    gdf.to_file(
        sortie_gpkg,
        driver="GPKG",
        layer="depressions_fermees"
    )

    print("GeoPackage enregistré :", sortie_gpkg)
    print("Nombre final de dépressions :", len(gdf))
    print("Traitement terminé.")

    return mnt_corrige, gdf

 
 chargemnt_identifie_et_comble_depressions(r"H:\info\projet\analyse\donnees\mnt_bassin.tif",
     r"H:\info\projet\analyse\donnees\mnt_corrige.tif",
     r"H:\info\projet\analyse\donnees\depression.gpkg",
     profondeur_min=0.10,
     surface_min=25)