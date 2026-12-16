import math
import rasterio
import matplotlib.pyplot as plt
import topotoolbox as tt

PENTE_MIN, PENTE_MAX = 0.005, 1.0
W_MIN = 0.001
NODATA = -9999.0


def lire(nom, chemin_dossier):
    with rasterio.open(f"{chemin_dossier}/{nom}.tif") as src:
        return src.read(1), src.profile


def lire_grilles(chemin_dossier):
    dem, profil = lire("mnt_corrige", chemin_dossier)
    pente, _ = lire("pente", chemin_dossier)
    W, _ = lire("W", chemin_dossier)
    reseau, _ = lire("reseau", chemin_dossier)

    return {
        "dem": dem,
        "pente": pente.clip(PENTE_MIN, PENTE_MAX),
        "W": W.clip(min=W_MIN),
        "reseau": reseau == 1,
        "flow": tt.FlowObject(tt.read_tif(f"{chemin_dossier}/mnt_corrige.tif")),
        "profil": profil,
        "resolution": profil["transform"].a,
    }


def calculer_composante_amont(pente, facteur_W, flow, resolution):
    n_pixels = flow.flow_accumulation().z
    aire_m2 = n_pixels * resolution**2
    w_moy = flow.flow_accumulation(facteur_W).z / n_pixels
    s_moy = flow.flow_accumulation(pente).z / n_pixels
    return w_moy * s_moy * aire_m2 ** 0.5


def calculer_composante_aval(flow, pente, facteur_W, reseau, resolution):
    nl, nc = pente.shape
    cout = (1.0 / (facteur_W * pente)).ravel(order="F")
    est_riviere = reseau.ravel(order="F")
    d_dn = cout * 0.0

    src, tgt = flow.source, flow.target
    racine2 = 2 ** 0.5
    for k in range(len(src) - 1, -1, -1):
        s, t = src[k], tgt[k]
        if est_riviere[s]:
            d_dn[s] = 0.0
            continue
        diagonal = (s % nl != t % nl) and (s // nl != t // nl)
        ds = resolution * (racine2 if diagonal else 1.0)
        d_dn[s] = d_dn[t] + ds * cout[s]
    return d_dn.reshape((nl, nc), order="F")
       
    return d_dn.reshape(nl, nc)


def calculer_indice_connectivite(d_up, d_dn, reseau):
    ic = d_up.astype("float32") * float("nan")
    ok = (d_dn > 0) & (d_up > 0) & ~reseau
    rapport = d_up[ok] / d_dn[ok]
    ic[ok] = [math.log10(v) for v in rapport]
    return ic


def enregistrer_raster(tableau, chemin_sortie, profil_raster):
    profil = profil_raster.copy()
    profil.update(dtype="float32", count=1, nodata=NODATA, compress="lzw")
    sortie = tableau.astype("float32")
    sortie[sortie != sortie] = NODATA
    with rasterio.open(chemin_sortie, "w", **profil) as dst:
        dst.write(sortie, 1)


def afficher_carte_IC(indice_IC, nom_vallee, chemin_figure=None):
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(indice_IC, cmap="viridis")
    fig.colorbar(im, ax=ax, label="IC (log10, sans unité)")
    ax.set_title(f"Indice de connectivité – {nom_vallee}")
    ax.set_axis_off()
    if chemin_figure:
        fig.savefig(chemin_figure, dpi=200, bbox_inches="tight")
    plt.show()


def afficher_histogramme_IC(indice_IC, nom_vallee, chemin_figure=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    valeurs = indice_IC[indice_IC == indice_IC]
    ax.hist(valeurs, bins=80)
    ax.set_xlabel("IC (log10)")
    ax.set_ylabel("Nombre de pixels")
    ax.set_title(f"Distribution de l'IC – {nom_vallee}")
    if chemin_figure:
        fig.savefig(chemin_figure, dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    ch = r"H:\\TD_info\\donnees\\donnees_vraies\\sorties_SG1"
    ch2= r"H:\\TD_info\\donnees\\donnees_calculees\\sorties_SG2"

    g = lire_grilles(ch)
    d_up = calculer_composante_amont(g["pente"], g["W"], g["flow"], g["resolution"])
    d_dn = calculer_composante_aval(g["flow"], g["pente"], g["W"], g["reseau"], g["resolution"])
    ic = calculer_indice_connectivite(d_up, d_dn, g["reseau"])

    enregistrer_raster(ic, f"{ch2}/ic.tif", g["profil"])
    afficher_carte_IC(ic, "ma vallée")
    afficher_histogramme_IC(ic, "ma vallée")
   
ch="H:\\TD_info\\donnees\\donnees_vraies\\sorties_SG1"
lire_grilles(ch)