#Léa
import rasterio
from pathlib import Path
import geopandas as gpd

def filtrer_donnees(chemin,contours_bassin):
    dossier= Path(contours_bassin)
    donnees= Path(chemin)
    
    fichier_contours= next(dossier.glob("*,shp"))
    contours=gpd.file(fichier_contours)
    
    if contours.crs is None :
        contours = contours.set_crs(ESPG:2154)
                                        


def fusionner_mnt(chemin):
    dossier = Path("chemin")
    fichiers = list(dossier.interdir())
    rasterio.open(chemin + dossier)
    rasterio.merge()
    
    
fusionner_mnt("H:\info\projet\analyse\donnees\DEM\DEM\RGEALTI_2-0_5M_ASC_LAMB93-IGN69_D064_2021-04-19\RGEALTI\1_DONNEES_LIVRAISON_2021-10-00009\RGEALTI_MNT_5M_ASC_LAMB93_IGN69_D064")

"C:/Users/llimet/Downloads/bassins_versants.shp"