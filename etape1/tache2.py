#Léa
import rasterio
from pathlib import Path
import geopandas as gpd
from shapely.geometry import box
from functools import partial
from rasterio.merge import merge

from pathlib import Path
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from shapely.geometry import box

CRS = "EPSG:2154"
dossier_contours = Path(r"H:\info\projet\analyse\donnees\contours")
dossier_asc = Path(r"H:\info\projet\analyse\donnees\DEM\DEM\RGEALTI_2-0_5M_ASC_LAMB93-IGN69_D065_2020-02-11\RGEALTI\1_DONNEES_LIVRAISON_2021-10-00009\RGEALTI_MNT_5M_ASC_LAMB93_IGN69_D065")
sortie_tif = Path("mnt_bassin.tif")

# 1. Charger le bassin versant
shp = next(dossier_contours.glob("*.shp"))
bassin = gpd.read_file(shp)
if bassin.crs is None:
    bassin = bassin.set_crs(CRS)
else:
    bassin = bassin.to_crs(CRS)
geom_bassin = bassin.geometry.union_all()

# 2. Garder seulement les .asc qui touchent le bassin
dalles_ok = []
for f in sorted(dossier_asc.rglob("*.asc")):
    with rasterio.open(f) as src:
        b = src.bounds
        emprise = gpd.GeoDataFrame({"geometry": [box(b.left, b.bottom, b.right, b.top)]}, crs=src.crs or CRS)
        emprise = emprise.to_crs(CRS)
        if emprise.geometry.iloc[0].intersects(geom_bassin):
            dalles_ok.append(f)

print("Dalles retenues :", len(dalles_ok))

# 3. Fusionner en un seul .tif
srcs = [rasterio.open(f) for f in dalles_ok]
mosaic, transform = merge(srcs)
meta = srcs[0].meta.copy()
meta.update({"driver": "GTiff", "height": mosaic.shape[1], "width": mosaic.shape[2], "transform": transform, "crs": CRS})

with rasterio.open(sortie_tif, "w", **meta) as dst:
    dst.write(mosaic)

for s in srcs:
    s.close()

print("Fini :", sortie_tif)