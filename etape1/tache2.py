#Léa

from pathlib import Path
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from shapely.geometry import box

#d'abord je récupère les mnt qui touchent le bassin pour les fusionner après

def fusionner_mnt_bassin(dossier_contours, dossier_asc, sortie_tif, crs="EPSG:2154"):
    shp = next(Path(dossier_contours).glob("*.shp"))
    bassin = gpd.read_file(shp)
    if bassin.crs is None:
        bassin = bassin.set_crs(crs)
    else:
        bassin = bassin.to_crs(crs)
    geom_bassin = bassin.geometry.union_all()

    dalles_ok = []
    for f in sorted(Path(dossier_asc).rglob("*.asc")):
        with rasterio.open(f) as src:
            b = src.bounds
            emprise = gpd.GeoDataFrame(
                {"geometry": [box(b.left, b.bottom, b.right, b.top)]},
                crs=src.crs or crs,
            )
            emprise = emprise.to_crs(crs)
            if emprise.geometry.iloc[0].intersects(geom_bassin):
                dalles_ok.append(f)

    srcs = [rasterio.open(f) for f in dalles_ok]
    mosaic, transform = merge(srcs)
    meta = srcs[0].meta.copy()
    meta.update(
        {
            "driver": "GTiff",
            "height": mosaic.shape[1],
            "width": mosaic.shape[2],
            "transform": transform,
            "crs": crs,
        }
    )

    Path(sortie_tif).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(sortie_tif, "w", **meta) as dst:
        dst.write(mosaic)

    for s in srcs:
        s.close()

    return sortie_tif


fusionner_mnt_bassin(r"H:\info\projet\analyse\donnees\contours",r"H:\info\projet\analyse\donnees\DEM\DEM\RGEALTI_2-0_5M_ASC_LAMB93-IGN69_D065_2020-02-11\RGEALTI\1_DONNEES_LIVRAISON_2021-10-00009\RGEALTI_MNT_5M_ASC_LAMB93_IGN69_D065",r"H:\info\projet\analyse\donnees\mnt_bassin.tif")