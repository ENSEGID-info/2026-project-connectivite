
from .tache1 import lire_grilles
from .tache1 import calculer_composante_amont
from .tache1 import calculer_composante_aval
from .tache1 import calculer_indice_connectivite
from .tache1 import enregistrer_raster
from .tache1 import afficher_carte_IC
from .tache1 import afficher_histogramme_IC

def etape2_main():
    ch = r"H:\\TD_info\\donnees\\donnees_vraies\\sorties_SG1"
    ch2= r"H:\\TD_info\\donnees\\donnees_calculees\\sorties_SG2"

    g = lire_grilles(ch)
    d_up = calculer_composante_amont(g["pente"], g["W"], g["flow"], g["resolution"])
    d_dn = calculer_composante_aval(g["flow"], g["pente"], g["W"], g["reseau"], g["resolution"])
    ic = calculer_indice_connectivite(d_up, d_dn, g["reseau"])

    enregistrer_raster(ic, f"{ch2}/ic.tif", g["profil"])
    afficher_carte_IC(ic, "ma vallée")
    afficher_histogramme_IC(ic, "ma vallée")
