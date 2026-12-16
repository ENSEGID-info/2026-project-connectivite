#Léa

from pathlib import Path
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.merge import merge
from shapely.geometry import box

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


#charge le mnt 


def charger_mnt(chemin_tif):
    
    with rasterio.open(chemin_tif) as src:
        mnt = src.read(1)
        transform = src.transform
        crs = src.crs
        nodata = src.nodata
        
    return mnt, transform, crs, nodata

charger_mnt( r"H:\info\projet\analyse\donnees\mnt_bassin.tif")