#Léa
import rasterio
from pathlib import Path
import geopandas as gpd
from shapely.geometry import box
from functools import partial
from rasterio.merge import merge

#premier ensemble de fonctions fonction 1

def defcontours(chemin, contours_bassin):
    dossier= Path(contours_bassin)
    donnees= Path(chemin)
    
    fichier_contours= next(dossier.glob("*,shp"))
    contours=gpd.file(fichier_contours)
    
    if contours.crs is None :
        contours = contours.set_crs("EPSG:2154")
        bassin_geom = contours.geometry.union_all() 
    return bassin_geom,contours

def filtrer_donnees(bassin_geom,donnees,crs_bassin):
    with rasterio.open(donnees) as src:
        b = src.bounds 
                      
        if src.crs is not None:
            crs_mnt = src.crs
        else:
            crs_mnt="EPSG:2154"
            
    emprise_mnt= gpd.GeoDataFrame({"geometry":[box(b.left,b.bottom,b.right,b.top)]},crs=crs_mnt)
    
    if str(emprise_mnt.crs) != str(crs_bassin):
        emprise_mnt = emprise_mnt.to_crs(crs_bassin)
        
    return bool(emprise_mnt.intersects(bassin_geom).iloc[0])
     
        
bassin_geom, contours = defcontours("H:\info\projet\analyse\donnees\DEM\DEM\RGEALTI_2-0_5M_ASC_LAMB93-IGN69_D064_2021-04-19\RGEALTI\1_DONNEES_LIVRAISON_2021-10-00009\RGEALTI_MNT_5M_ASC_LAMB93_IGN69_D064",
                          "C:/Users/llimet/Downloads/bassins_versants.shp")    
donnees = "H:\info\projet\analyse\donnees\DEM\DEM\RGEALTI_2-0_5M_ASC_LAMB93-IGN69_D064_2021-04-19\RGEALTI\1_DONNEES_LIVRAISON_2021-10-00009\RGEALTI_MNT_5M_ASC_LAMB93_IGN69_D064"
tous_les_mnt = sorted(donnees.rglob("*,asc"))
mnt_sur_bassin= list(filter(partial(filtrer_donnees, bassin_geom=bassin_geom, crs_bassin=contours.crs),tous_les_mnt))
        
print("MNT retenus:",mnt_sur_bassin)

