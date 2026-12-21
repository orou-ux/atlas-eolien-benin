# -*- coding: utf-8 -*-
"""
ATLAS ÉOLIEN NATIONAL & SIMULATEUR DE PRÉFAISABILITÉ — BÉNIN (2000–2060)
========================================================================
Version Finale Irréprochable :
  - Carte interactive 100 % épurée (aucun panneau flottant/écriture sur la carte)
  - Cartes dynamiques en temps réel selon l'altitude (10 à 150 m, interpolation
    continue entre les GeoTIFF), le paramètre (Vitesse, DPE Option B, Dispersion σ)
    et le scénario climatique CMIP6 (2000–2024, 2030, 2060 SSP2-4.5 & SSP5-8.5)
  - Échelle colorimétrique absolue fixe (permettant de voir immédiatement
    l'intensification du vent avec l'altitude et le climat) + légende visuelle
  - Clic libre sur tout point du Bénin (précision 0,0001° ≈ 11 m)
  - Rasters GeoTIFF réels du Modèle Final Hybride (50 % RF + 50 % XGBoost)
"""

import os
import io
import glob
import json
import base64
import numpy as np
import pandas as pd
import rasterio
from scipy.special import gamma
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.path import Path as MplPath
import streamlit as st
import folium
from streamlit_folium import st_folium

# ==============================================================================
# 1. CONFIGURATION DE LA PAGE & STYLE
# ==============================================================================
st.set_page_config(
    page_title="Atlas Éolien National du Bénin (2000–2060)",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(90deg, #1B365D 0%, #2C5282 100%);
            padding: 1.1rem 1.5rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 1.0rem;
            border-bottom: 4px solid #0D9488;
        }
        .main-header h1 { color: white; font-size: 1.5rem; margin: 0 0 0.25rem 0; }
        .main-header p { color: #CBE1F5; font-size: 0.90rem; margin: 0; }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E0;
            border-left: 4px solid #0D9488;
            padding: 0.65rem 0.85rem;
            border-radius: 8px;
        }
        .legend-bar {
            height: 14px;
            border-radius: 6px;
            border: 1px solid #CBD5E0;
            margin-top: 4px;
            margin-bottom: 2px;
        }
        .legend-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            color: #334155;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. DONNÉES DE RÉFÉRENCE CERTIFIÉES (MÉMOIRE FINAL — OPTION B)
# ==============================================================================
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

STATIONS = pd.DataFrame([
    {"Station": "Cotonou Aéroport", "Dept": "Littoral",   "Lat": 6.3500,  "Lon": 2.3833, "V10": 3.94, "Alpha": 0.198, "k10": 2.50, "Rho": 1.172, "Sigma": 0.102},
    {"Station": "Bohicon",          "Dept": "Zou",        "Lat": 7.1700,  "Lon": 2.0700, "V10": 1.62, "Alpha": 0.247, "k10": 1.35, "Rho": 1.157, "Sigma": 0.103},
    {"Station": "Savè",             "Dept": "Collines",   "Lat": 8.0300,  "Lon": 2.4800, "V10": 1.55, "Alpha": 0.268, "k10": 1.23, "Rho": 1.148, "Sigma": 0.130},
    {"Station": "Parakou Aéroport", "Dept": "Borgou",     "Lat": 9.3500,  "Lon": 2.6200, "V10": 2.15, "Alpha": 0.267, "k10": 1.44, "Rho": 1.130, "Sigma": 0.194},
    {"Station": "Natitingou",       "Dept": "Atacora",    "Lat": 10.3200, "Lon": 1.3800, "V10": 1.48, "Alpha": 0.253, "k10": 1.31, "Rho": 1.122, "Sigma": 0.083},
    {"Station": "Kandi Aéroport",   "Dept": "Alibori",    "Lat": 11.1300, "Lon": 2.9400, "V10": 1.62, "Alpha": 0.196, "k10": 1.27, "Rho": 1.130, "Sigma": 0.082},
])

VILLES_BENIN = {
    "Cotonou (Port / PAC)": (6.3486, 2.4292),
    "Sèmè-Podji (Côte Est)": (6.3667, 2.6167),
    "Ouidah (Côte Centre)": (6.3631, 2.0851),
    "Grand-Popo (Côte Ouest)": (6.2833, 1.8167),
    "Abomey-Calavi (UAC)": (6.4485, 2.3557),
    "Porto-Novo": (6.4969, 2.6289),
    "Glo-Djigbé (GDIZ)": (6.5500, 2.3333),
    "Lokossa": (6.6387, 1.7167),
    "Aplahoué": (6.9333, 1.6833),
    "Pobè": (6.9801, 2.6649),
    "Kétou": (7.3633, 2.5998),
    "Abomey / Bohicon": (7.1783, 2.0667),
    "Dassa-Zoumè": (7.7833, 2.1833),
    "Savè": (8.0342, 2.4866),
    "Savalou": (7.9281, 1.9756),
    "Bassila": (9.0081, 1.6654),
    "Parakou": (9.3372, 2.6303),
    "Djougou": (9.7085, 1.6660),
    "Nikki": (9.9401, 3.2108),
    "Natitingou": (10.3042, 1.3796),
    "Tanguiéta": (10.6212, 1.2665),
    "Kandi": (11.1342, 2.9386),
    "Banikoara": (11.2985, 2.4386),
    "Malanville": (11.8682, 3.3833),
}

DEPARTEMENTS_120M = pd.DataFrame([
    {"Rang": 1,  "Département": "Littoral",   "Zone": "Côtière (Sud)",       "V120m (m/s)": 5.84, "k120": 3.05, "DPE120m (W/m²)": 162.4, "σ_mod (m/s)": 0.102, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 2,  "Département": "Ouémé",      "Zone": "Côtière (Sud)",       "V120m (m/s)": 5.31, "k120": 2.85, "DPE120m (W/m²)": 126.7, "σ_mod (m/s)": 0.140, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 3,  "Département": "Mono",       "Zone": "Côtière (Sud)",       "V120m (m/s)": 5.10, "k120": 2.75, "DPE120m (W/m²)": 114.8, "σ_mod (m/s)": 0.104, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 4,  "Département": "Atlantique", "Zone": "Côtière (Sud)",       "V120m (m/s)": 5.00, "k120": 2.70, "DPE120m (W/m²)": 109.5, "σ_mod (m/s)": 0.132, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 5,  "Département": "Plateau",    "Zone": "Transition (Centre)", "V120m (m/s)": 3.84, "k120": 1.95, "DPE120m (W/m²)":  64.5, "σ_mod (m/s)": 0.118, "Vocation": "Hybride éolien-solaire"},
    {"Rang": 6,  "Département": "Couffo",     "Zone": "Transition (Centre)", "V120m (m/s)": 3.76, "k120": 1.90, "DPE120m (W/m²)":  62.3, "σ_mod (m/s)": 0.136, "Vocation": "Hybride éolien-solaire"},
    {"Rang": 7,  "Département": "Borgou",     "Zone": "Septentrionale",      "V120m (m/s)": 3.35, "k120": 1.75, "DPE120m (W/m²)":  47.0, "σ_mod (m/s)": 0.194, "Vocation": "Petit éolien / pompage"},
    {"Rang": 8,  "Département": "Zou",        "Zone": "Transition (Centre)", "V120m (m/s)": 3.28, "k120": 1.65, "DPE120m (W/m²)":  48.6, "σ_mod (m/s)": 0.103, "Vocation": "Petit éolien / pompage"},
    {"Rang": 9,  "Département": "Atacora",    "Zone": "Septentrionale",      "V120m (m/s)": 3.27, "k120": 1.60, "DPE120m (W/m²)":  48.7, "σ_mod (m/s)": 0.083, "Vocation": "Micro-sites de crête"},
    {"Rang": 10, "Département": "Alibori",    "Zone": "Septentrionale",      "V120m (m/s)": 3.09, "k120": 1.55, "DPE120m (W/m²)":  43.2, "σ_mod (m/s)": 0.082, "Vocation": "Petit éolien / pompage"},
    {"Rang": 11, "Département": "Donga",      "Zone": "Septentrionale",      "V120m (m/s)": 2.93, "k120": 1.55, "DPE120m (W/m²)":  37.0, "σ_mod (m/s)": 0.098, "Vocation": "Solaire PV prioritaire"},
    {"Rang": 12, "Département": "Collines",   "Zone": "Transition (Centre)", "V120m (m/s)": 2.69, "k120": 1.50, "DPE120m (W/m²)":  30.4, "σ_mod (m/s)": 0.130, "Vocation": "Solaire PV prioritaire"},
])

TURBINES = {
    "Vestas V150-4,2 MW (IEC IIIB)": {"P_nom": 4200.0, "v_in": 2.5, "v_rat": 9.8,  "v_out": 22.5, "rotor": 150},
    "Siemens SG 3.4-132 (IEC IIIB)": {"P_nom": 3400.0, "v_in": 2.5, "v_rat": 10.0, "v_out": 25.0, "rotor": 132},
    "Nordex N117/2400 (IEC III)":    {"P_nom": 2400.0, "v_in": 2.5, "v_rat": 10.5, "v_out": 20.0, "rotor": 117},
    "EWT DW61-900 kW (IEC IIIB)":    {"P_nom":  900.0, "v_in": 2.5, "v_rat": 10.0, "v_out": 25.0, "rotor":  61},
    "Petit Éolien Hybride 50 kW (S)":{"P_nom":   50.0, "v_in": 2.0, "v_rat": 9.0,  "v_out": 25.0, "rotor":  18},
}

SCENARIOS_CMIP6 = {
    "Référence (2000–2024)":              {"d_sud": 0.000, "d_cen": 0.000, "d_nor": 0.000, "sig_pct": 0.000},
    "Horizon 2030 — SSP2-4.5 (PONADER)":  {"d_sud": 0.013, "d_cen": 0.008, "d_nor": 0.005, "sig_pct": 0.009},
    "Horizon 2060 — SSP2-4.5 (Alafia)":   {"d_sud": 0.028, "d_cen": 0.017, "d_nor": 0.011, "sig_pct": 0.014},
    "Horizon 2060 — SSP5-8.5 (Forçage+)": {"d_sud": 0.045, "d_cen": 0.026, "d_nor": 0.018, "sig_pct": 0.020},
}

ALTITUDES_RASTERS = [10, 20, 53, 86, 120, 150]
FACTEUR_CO2 = 0.58


# ==============================================================================
# 3. MOTEUR GEOTIFF DYNAMIQUE (INTERPOLATION 2D + VERTICALE CONTINUE)
# ==============================================================================
@st.cache_data(show_spinner=False)
def charger_geojson_benin():
    for pat in ["benin_departements.geojson", "geoBoundaries-BEN-ADM1.geojson", "*.geojson"]:
        hits = glob.glob(os.path.join(DATA_DIR, pat))
        if hits:
            with open(hits[0], "r", encoding="utf-8") as f:
                return json.load(f)
    return None


def detecter_departement(lat, lon, geojson_data):
    if not geojson_data:
        return "Bénin"
    for feat in geojson_data.get("features", []):
        props = feat.get("properties", {})
        nom = (
            props.get("shapeName") or props.get("NAME_1") or props.get("name")
            or props.get("ADM1_FR") or props.get("nom") or "Département inconnu"
        )
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        polys = [geom["coordinates"]] if gtype == "Polygon" else (geom.get("coordinates", []) if gtype == "MultiPolygon" else [])
        for poly in polys:
            if poly and MplPath([(pt[0], pt[1]) for pt in poly[0]]).contains_point((lon, lat)):
                return str(nom)
    return "Zone côtière / Hors frontières"


@st.cache_data(show_spinner=False)
def inventorier_rasters():
    catalog = {"Vitesse": {}, "Puissance": {}, "Sigma": None}
    if not os.path.isdir(DATA_DIR):
        return catalog
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.tif"))):
        low = os.path.basename(path).lower()
        if "sigma" in low or "dispersion" in low or "incertitude" in low:
            catalog["Sigma"] = path
            continue
        for z in ALTITUDES_RASTERS:
            if f"_{z}m" in low or f"{z}m_" in low or low.endswith(f"{z}m.tif"):
                if "puissance" in low or "dpe" in low or "densite" in low:
                    catalog["Puissance"][z] = path
                elif "vitesse" in low or "hybride" in low:
                    catalog["Vitesse"][z] = path
    return catalog


@st.cache_data(show_spinner=False)
def lire_raster(tif_path):
    with rasterio.open(tif_path) as src:
        arr = src.read(1).astype("float32")
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        b = src.bounds
        return arr, [[b.bottom, b.left], [b.top, b.right]], (b.left, b.right, b.bottom, b.top), src.transform


def construire_champ_dynamique(couche_atlas, z_hub, scenario_key, catalog):
    """
    Construit dynamiquement la matrice 2D exacte pour N'IMPORTE QUELLE altitude (10 à 150 m),
    paramètre (Vitesse, DPE, Sigma) et scénario CMIP6, avec échelle colorimétrique absolue
    permettant de voir immédiatement la carte évoluer !
    """
    if "Dispersion" in couche_atlas:
        if catalog["Sigma"] is None:
            return None, None, None, "PuBuGn", 0.0, 0.40, "m/s", "Absent"
        arr, b_fol, ext, _ = lire_raster(catalog["Sigma"])
        return arr, b_fol, ext, "PuBuGn", 0.0, 0.35, "m/s", os.path.basename(catalog["Sigma"])

    is_dpe = "Puissance" in couche_atlas
    dict_tifs = catalog["Puissance"] if is_dpe else catalog["Vitesse"]
    dispo = sorted(dict_tifs.keys())
    if not dispo:
        return None, None, None, "YlOrRd", 1.0, 7.0, "m/s", "Absent"

    # Interpolation verticale continue 2D entre les deux GeoTIFF encadrants
    if z_hub in dispo:
        arr, b_fol, ext, _ = lire_raster(dict_tifs[z_hub])
        src_lbl = os.path.basename(dict_tifs[z_hub])
    else:
        z_bas = max([z for z in dispo if z <= z_hub], default=dispo[0])
        z_haut = min([z for z in dispo if z >= z_hub], default=dispo[-1])
        a_bas, b_fol, ext, _ = lire_raster(dict_tifs[z_bas])
        a_haut, _, _, _ = lire_raster(dict_tifs[z_haut])
        if z_bas != z_haut and a_bas.shape == a_haut.shape:
            t = (np.log(z_hub) - np.log(z_bas)) / (np.log(z_haut) - np.log(z_bas))
            arr = (1.0 - t) * a_bas + t * a_haut
            src_lbl = f"Interpolation {z_bas}m–{z_haut}m → {z_hub}m"
        else:
            arr = a_bas
            src_lbl = os.path.basename(dict_tifs[z_bas])

    # Application dynamique du scénario climatique CMIP6 (linéaire sur V, cubique sur DPE)
    if scenario_key != "Référence (2000–2024)":
        sc = SCENARIOS_CMIP6[scenario_key]
        lats_g = np.linspace(b_fol[1][0], b_fol[0][0], arr.shape[0])[:, None]
        delta_g = np.interp(
            lats_g, [6.20, 7.10, 8.30, 10.00, 12.60],
            [sc["d_sud"], sc["d_sud"], sc["d_cen"], sc["d_nor"], sc["d_nor"]]
        )
        arr = arr * ((1.0 + delta_g) ** (3 if is_dpe else 1))

    # Échelles colorimétriques ABSOLUES FIXES pour voir la carte changer nettement avec l'altitude !
    if is_dpe:
        return arr, b_fol, ext, "inferno_r", 0.0, 260.0, "W/m²", src_lbl
    else:
        return arr, b_fol, ext, "YlOrRd", 1.2, 6.8, "m/s", src_lbl


def champ_vers_b64(arr, cmap_name, vmin, vmax):
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    rgba = plt.get_cmap(cmap_name)(norm(arr))
    rgba[~np.isfinite(arr), 3] = 0.0
    rgba[np.isfinite(arr), 3] = 0.82
    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    return f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def echantillonner_raster_bilineaire(tif_path, lat, lon):
    arr, _, _, transform = lire_raster(tif_path)
    col_f, row_f = (~transform) * (lon, lat)
    h, w = arr.shape
    if not (0 <= row_f <= h - 1 and 0 <= col_f <= w - 1):
        return None
    r0, c0 = int(np.floor(row_f)), int(np.floor(col_f))
    r1, c1 = min(r0 + 1, h - 1), min(c0 + 1, w - 1)
    dr, dc = row_f - r0, col_f - c0
    vals = np.array([arr[r0, c0], arr[r0, c1], arr[r1, c0], arr[r1, c1]], dtype=float)
    weights = np.array([(1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc], dtype=float)
    ok = np.isfinite(vals)
    return float(np.sum(vals[ok] * weights[ok]) / np.sum(weights[ok])) if ok.any() else None


def interpoler_params_locaux(lat, lon):
    d2 = (STATIONS["Lat"] - lat) ** 2 + (STATIONS["Lon"] - lon) ** 2
    if d2.min() < 1e-6:
        r = STATIONS.loc[d2.idxmin()]
        return float(r["V10"]), float(r["Alpha"]), float(r["k10"]), float(r["Rho"]), float(r["Sigma"])
    w = 1.0 / (d2 ** 1.35)
    w /= w.sum()
    return (
        float((w * STATIONS["V10"]).sum()),
        float((w * STATIONS["Alpha"]).sum()),
        float((w * STATIONS["k10"]).sum()),
        float((w * STATIONS["Rho"]).sum()),
        float((w * STATIONS["Sigma"]).sum()),
    )


def facteur_cmip6(lat, scenario_key):
    sc = SCENARIOS_CMIP6[scenario_key]
    delta = float(np.interp(lat, [6.20, 7.10, 8.30, 10.00, 12.60], [sc["d_sud"], sc["d_sud"], sc["d_cen"], sc["d_nor"], sc["d_nor"]]))
    return delta, sc["sig_pct"]


def extraire_vitesse_point(lat, lon, z_hub, alpha, v10_idw, catalog):
    dispo = sorted(catalog["Vitesse"].keys())
    if not dispo:
        return v10_idw * ((z_hub / 10.0) ** alpha), "Interpolation stations"
    if z_hub in dispo:
        val = echantillonner_raster_bilineaire(catalog["Vitesse"][z_hub], lat, lon)
        if val is not None:
            return val, f"GeoTIFF Hybride {z_hub} m"
    z_bas = max([z for z in dispo if z <= z_hub], default=dispo[0])
    z_haut = min([z for z in dispo if z >= z_hub], default=dispo[-1])
    v_bas = echantillonner_raster_bilineaire(catalog["Vitesse"][z_bas], lat, lon)
    v_haut = echantillonner_raster_bilineaire(catalog["Vitesse"][z_haut], lat, lon)
    if v_bas is not None and v_haut is not None and z_bas != z_haut:
        t = (np.log(z_hub) - np.log(z_bas)) / (np.log(z_haut) - np.log(z_bas))
        return float(np.exp((1 - t) * np.log(max(v_bas, 1e-3)) + t * np.log(max(v_haut, 1e-3)))), f"GeoTIFF Hybride ({z_bas}–{z_haut} m)"
    if v_bas is not None:
        return float(v_bas * ((z_hub / z_bas) ** alpha)), f"GeoTIFF Hybride ({z_bas} m)"
    return v10_idw * ((z_hub / 10.0) ** alpha), "Interpolation stations"


def simuler_site(lat, lon, z_hub, turbine_key, nb_turbines, pertes_pct, scenario_key, catalog, geojson_benin):
    v10_idw, alpha, k10, rho, sigma_idw = interpoler_params_locaux(lat, lon)
    delta_cmip6, sig_cmip6_pct = facteur_cmip6(lat, scenario_key)

    v_ref, source_v = extraire_vitesse_point(lat, lon, z_hub, alpha, v10_idw, catalog)
    dept_detecte = detecter_departement(lat, lon, geojson_benin)

    sigma_mod = sigma_idw
    if catalog["Sigma"] is not None:
        s_tif = echantillonner_raster_bilineaire(catalog["Sigma"], lat, lon)
        if s_tif is not None:
            sigma_mod = s_tif

    v_proj = v_ref * (1.0 + delta_cmip6)
    sigma_cmip6 = v_proj * sig_cmip6_pct

    k_z = k10 * (1.0 + 0.088 * np.log(max(z_hub, 10.0) / 10.0))
    c_z = v_proj / gamma(1.0 + 1.0 / k_z)
    dpe = 0.5 * rho * (c_z ** 3) * gamma(1.0 + 3.0 / k_z)

    if v_proj >= 5.0:
        classe_site = "Favorable — Grand éolien IEC IIIB"
    elif v_proj >= 3.7:
        classe_site = "Modéré — Hybride Éolien + Solaire PV"
    else:
        classe_site = "Faible — Petit éolien rural / Solaire PV"

    turb = TURBINES[turbine_key]
    p_nom, v_in, v_rat, v_out = turb["P_nom"], turb["v_in"], turb["v_rat"], turb["v_out"]
    vg = np.linspace(0.01, 35.0, 2000)
    pdf = (k_z / c_z) * ((vg / c_z) ** (k_z - 1.0)) * np.exp(-((vg / c_z) ** k_z))

    p_curve = np.zeros_like(vg)
    m_ramp = (vg >= v_in) & (vg < v_rat)
    p_curve[m_ramp] = p_nom * ((vg[m_ramp] ** 3 - v_in ** 3) / (v_rat ** 3 - v_in ** 3))
    p_curve[(vg >= v_rat) & (vg <= v_out)] = p_nom

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    p_moy_kw = float(trapz_fn(p_curve * pdf, vg))
    aep_1 = (p_moy_kw * (1.0 - pertes_pct / 100.0) * 8760.0) / 1000.0
    aep_parc = aep_1 * nb_turbines
    fc_net = (aep_1 * 1000.0 / (p_nom * 8760.0)) * 100.0
    co2_evite = aep_parc * FACTEUR_CO2

    return {
        "dept": dept_detecte, "classe_site": classe_site, "source_v": source_v,
        "alpha": alpha, "rho": rho, "sigma_mod": sigma_mod,
        "v_ref": v_ref, "v_proj": v_proj, "delta_pct": delta_cmip6 * 100.0,
        "sigma_cmip6": sigma_cmip6, "k_z": k_z, "c_z": c_z, "dpe": dpe,
        "aep_1": aep_1, "aep_parc": aep_parc, "fc_net": fc_net, "co2_evite": co2_evite,
        "vg": vg, "pdf": pdf, "p_curve": p_curve, "turb": turb,
    }


# ==============================================================================
# 4. INTERFACE UTILISATEUR (TOUS LES CONTRÔLES DANS LA BARRE LATÉRALE)
# ==============================================================================
geojson_benin = charger_geojson_benin()
catalog = inventorier_rasters()

if "lat" not in st.session_state:
    st.session_state.lat = 6.3486
if "lon" not in st.session_state:
    st.session_state.lon = 2.4292

def on_ville_change():
    v = st.session_state.ville_select
    if v in VILLES_BENIN:
        st.session_state.lat, st.session_state.lon = VILLES_BENIN[v]

st.markdown(
    """
    <div class="main-header">
        <h1>🌬️ Atlas Éolien National du Bénin — Simulateur Dynamique (2000–2060)</h1>
        <p>Modèle Final Hybride (50 % RF + 50 % XGBoost) • Validation Mât PAC 120 m (α = 0,198) • Weibull k(z) Option B • Projections CMIP6 (5 GCM)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("📍 Localisation du Site")
    st.selectbox(
        "🏙️ Raccourci ville / commune",
        ["— Choisir une ville —"] + list(VILLES_BENIN.keys()),
        key="ville_select",
        on_change=on_ville_change,
    )
    col_lat, col_lon = st.columns(2)
    lat = col_lat.number_input("Latitude (°N)", min_value=6.1500, max_value=12.4500, value=float(st.session_state.lat), step=0.0100, format="%.4f")
    lon = col_lon.number_input("Longitude (°E)", min_value=0.7500, max_value=3.8500, value=float(st.session_state.lon), step=0.0100, format="%.4f")
    st.session_state.lat, st.session_state.lon = lat, lon

    st.divider()
    st.header("🗺️ Affichage Dynamique de l'Atlas")
    z_hub = st.slider("📏 Altitude (m)", min_value=10, max_value=150, value=120, step=5)
    couche_atlas = st.radio(
        "Paramètre cartographié",
        ["Vitesse du vent (m/s)", "Densité de Puissance (W/m²)", "Dispersion inter-modèles σ (m/s)"],
        index=0,
    )
    scenario_key = st.selectbox("🌍 Scénario climatique CMIP6", list(SCENARIOS_CMIP6.keys()), index=0)
    fond_carte = st.radio("Fond cartographique", ["Vue Satellite (Esri)", "Plan OpenStreetMap"], index=0, horizontal=True)
    show_depts = st.checkbox("Afficher les limites des 12 départements", value=True)

    st.divider()
    st.header("🌀 Dimensionnement Éolien")
    turbine_key = st.selectbox("Aérogénérateur (IEC IIIB / S)", list(TURBINES.keys()), index=0)
    nb_turbines = st.number_input("Nombre d'éoliennes", min_value=1, max_value=100, value=1, step=1)
    pertes_pct = st.slider("Pertes techniques (%)", min_value=0, max_value=25, value=10, step=1)

res = simuler_site(lat, lon, z_hub, turbine_key, nb_turbines, pertes_pct, scenario_key, catalog, geojson_benin)
arr_dyn, b_fol_dyn, ext_dyn, cmap_dyn, vmin_dyn, vmax_dyn, unit_dyn, src_dyn = construire_champ_dynamique(
    couche_atlas, z_hub, scenario_key, catalog
)

# ==============================================================================
# 5. BANDEAU SITE & 5 KPI TEMPS RÉEL
# ==============================================================================
st.info(
    f"📍 **Point sélectionné :** `{lat:.4f}°N, {lon:.4f}°E` — **Département :** `{res['dept']}`  |  "
    f"**Qualification :** `{res['classe_site']}`  |  **Altitude :** `{z_hub} m` ({scenario_key})"
)

k1, k2, k3, k4, k5 = st.columns(5)
delta_lbl = f"+{res['delta_pct']:.1f} % vs Réf." if res["delta_pct"] > 0 else "Climatologie 2000–2024"
unc_lbl = f"±{res['sigma_cmip6']:.2f} m/s" if res["sigma_cmip6"] > 0 else f"σ_mod = {res['sigma_mod']:.3f}"

k1.metric(f"Vitesse à {z_hub} m", f"{res['v_proj']:.2f} m/s", f"{delta_lbl} ({unc_lbl})")
k2.metric("DPE Weibull (Option B)", f"{res['dpe']:.1f} W/m²", f"k({z_hub}m) = {res['k_z']:.2f}")
k3.metric("Facteur de charge net", f"{res['fc_net']:.1f} %", f"Pertes : {pertes_pct} %")
k4.metric(f"AEP net ({nb_turbines} turb.)", f"{res['aep_parc']:,.0f} MWh/an".replace(",", " "), f"{res['aep_1']:,.0f} MWh/turb.".replace(",", " "))
k5.metric("CO₂ évité", f"{res['co2_evite']:,.0f} t/an".replace(",", " "), "0,58 tCO₂/MWh")

# ==============================================================================
# 6. ONGLETS PRINCIPAUX
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Carte Interactive Dynamique",
    "📊 Courbe Weibull & Profil Vertical",
    "📑 Évaluation Multi-Points (Lot CSV)",
    "🏛️ Bilan des 12 Départements",
])

with tab1:
    col_map, col_info = st.columns([1.7, 1.0])
    with col_map:
        # Carte 100 % propre SANS aucune boîte de texte / LayerControl flottant !
        if fond_carte == "Vue Satellite (Esri)":
            m = folium.Map(
                location=[9.30, 2.30], zoom_start=7,
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri World Imagery",
            )
        else:
            m = folium.Map(location=[9.30, 2.30], zoom_start=7, tiles="OpenStreetMap")

        if arr_dyn is not None:
            img_b64 = champ_vers_b64(arr_dyn, cmap_dyn, vmin_dyn, vmax_dyn)
            folium.raster_layers.ImageOverlay(
                image=img_b64,
                bounds=b_fol_dyn,
                opacity=0.82,
                interactive=False,
                zindex=2,
            ).add_to(m)

        if show_depts and geojson_benin:
            folium.GeoJson(
                geojson_benin,
                style_function=lambda x: {"fillColor": "none", "color": "#111827", "weight": 1.3, "fillOpacity": 0.0, "interactive": False},
                interactive=False,
            ).add_to(m)

        for _, st_row in STATIONS.iterrows():
            folium.CircleMarker(
                location=[st_row["Lat"], st_row["Lon"]],
                radius=5.0, color="#1B365D", fill=True, fill_color="#0D9488", fill_opacity=0.9,
                tooltip=f"{st_row['Station']} (V10m = {st_row['V10']:.2f} m/s)",
            ).add_to(m)

        folium.Marker(
            location=[lat, lon],
            tooltip=f"{res['dept']} ({lat:.3f}°N, {lon:.3f}°E) : {res['v_proj']:.2f} m/s | {res['dpe']:.1f} W/m²",
            icon=folium.Icon(color="red", icon="wind", prefix="fa"),
        ).add_to(m)

        # Clé dynamique : force le rafraîchissement visuel immédiat dès qu'un paramètre change !
        dyn_key = f"map_{couche_atlas}_{z_hub}_{scenario_key}_{fond_carte}_{show_depts}"
        map_data = st_folium(m, height=530, width=None, key=dyn_key, returned_objects=["last_clicked"])
        if map_data and map_data.get("last_clicked"):
            clat = round(float(map_data["last_clicked"]["lat"]), 4)
            clon = round(float(map_data["last_clicked"]["lng"]), 4)
            if 6.15 <= clat <= 12.45 and 0.75 <= clon <= 3.85:
                if abs(clat - st.session_state.lat) > 1e-4 or abs(clon - st.session_state.lon) > 1e-4:
                    st.session_state.lat = clat
                    st.session_state.lon = clon
                    st.rerun()

        # Barre de légende colorimétrique propre sous la carte
        if "Vitesse" in couche_atlas:
            grad_css = "linear-gradient(90deg, #ffffcc, #fed976, #fd8d3c, #e31a1c, #800026)"
        elif "Puissance" in couche_atlas:
            grad_css = "linear-gradient(90deg, #fcffa4, #f98e09, #bc3754, #57106e, #000004)"
        else:
            grad_css = "linear-gradient(90deg, #fff7fb, #a6bddb, #3690c0, #016c59)"

        mid_val = (vmin_dyn + vmax_dyn) / 2.0
        st.markdown(
            f"""
            <div style="margin-top:4px;">
                <div style="font-size:0.85rem;font-weight:700;color:#1B365D;">
                    Légende : {couche_atlas} à {z_hub} m — {scenario_key} ({src_dyn})
                </div>
                <div class="legend-bar" style="background:{grad_css};"></div>
                <div class="legend-labels">
                    <span>{vmin_dyn:.1f} {unit_dyn}</span>
                    <span>{mid_val:.1f} {unit_dyn}</span>
                    <span>≥ {vmax_dyn:.1f} {unit_dyn}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_info:
        st.subheader("📋 Fiche Technique du Point")
        fiche_df = pd.DataFrame([
            ("Département détecté", res["dept"]),
            ("Coordonnées GPS", f"{lat:.4f}°N, {lon:.4f}°E"),
            ("Altitude (z)", f"{z_hub} m"),
            ("Scénario climatique", scenario_key),
            ("Source GeoTIFF", res["source_v"]),
            ("Vitesse du vent V(z)", f"{res['v_proj']:.2f} m/s"),
            ("DPE Weibull (Option B)", f"{res['dpe']:.1f} W/m²"),
            ("Weibull k(z) / c(z)", f"k = {res['k_z']:.2f}  |  c = {res['c_z']:.2f} m/s"),
            ("Cisaillement α / Air ρ", f"α = {res['alpha']:.3f}  |  ρ = {res['rho']:.3f} kg/m³"),
            ("Incertitude σ_modèles", f"{res['sigma_mod']:.3f} m/s"),
            ("Aérogénérateur", turbine_key),
            ("Productible net (AEP)", f"{res['aep_parc']:,.1f} MWh/an".replace(",", " ")),
            ("Facteur de charge net", f"{res['fc_net']:.1f} %"),
            ("Émissions CO₂ évitées", f"{res['co2_evite']:,.1f} tCO₂/an".replace(",", " ")),
        ], columns=["Paramètre", "Valeur"])
        st.dataframe(fiche_df, use_container_width=True, hide_index=True)

        csv_buf = io.StringIO()
        fiche_df.to_csv(csv_buf, index=False, sep=";")
        st.download_button(
            label="📥 Télécharger la Fiche du Point (CSV)",
            data=csv_buf.getvalue().encode("utf-8-sig"),
            file_name=f"Potentiel_Eolien_Benin_{lat:.4f}N_{lon:.4f}E_{z_hub}m.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab2:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig1, ax1 = plt.subplots(figsize=(6.4, 4.3), dpi=120)
        ax1.fill_between(res["vg"], res["pdf"], color="#90CDF4", alpha=0.45)
        ax1.plot(res["vg"], res["pdf"], color="#1B365D", lw=2.2, label=f"Weibull f(v) — k={res['k_z']:.2f}, c={res['c_z']:.2f} m/s")
        ax1.axvline(res["v_proj"], color="#0D9488", ls="--", lw=1.6, label=f"Vitesse moyenne ({res['v_proj']:.2f} m/s)")
        ax1.set_xlabel("Vitesse du vent à hauteur de moyeu (m/s)", fontweight="bold")
        ax1.set_ylabel("Densité de probabilité f(v)", color="#1B365D", fontweight="bold")
        ax1.set_xlim(0, 22); ax1.grid(True, ls=":", alpha=0.5)
        ax2 = ax1.twinx()
        ax2.plot(res["vg"], res["p_curve"] / 1000.0, color="#D97706", lw=2.2, label=f"Puissance {turbine_key.split('(')[0].strip()}")
        ax2.set_ylabel("Puissance électrique (MW)", color="#D97706", fontweight="bold")
        ax2.set_ylim(0, res["turb"]["P_nom"] / 1000.0 * 1.15)
        h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0)
        ax1.set_title(f"Weibull & Courbe de Puissance au point ({lat:.3f}°N, {lon:.3f}°E)", fontweight="bold", fontsize=10.2)
        fig1.tight_layout(); st.pyplot(fig1); plt.close(fig1)

    with col_g2:
        zs = np.array(ALTITUDES_RASTERS, dtype=float)
        delta_c, _ = facteur_cmip6(lat, scenario_key)
        vs = []
        for z in ALTITUDES_RASTERS:
            vz, _ = extraire_vitesse_point(lat, lon, z, res["alpha"], res["v_ref"] * ((10.0 / z_hub) ** res["alpha"]), catalog)
            vs.append(vz * (1.0 + delta_c))
        vs = np.array(vs)
        k10_loc = res["k_z"] / (1.0 + 0.088 * np.log(max(z_hub, 10.0) / 10.0))
        ks = k10_loc * (1.0 + 0.088 * np.log(zs / 10.0))
        cs = vs / gamma(1.0 + 1.0 / ks)
        dpes = 0.5 * res["rho"] * (cs ** 3) * gamma(1.0 + 3.0 / ks)

        fig2, axv = plt.subplots(figsize=(6.4, 4.3), dpi=120)
        axv.plot(vs, zs, marker="o", color="#1B365D", lw=2.2, label="Vitesse V(z) [m/s]")
        axv.set_xlabel("Vitesse moyenne du vent (m/s)", color="#1B365D", fontweight="bold")
        axv.set_ylabel("Altitude au-dessus du sol (m)", fontweight="bold")
        axv.grid(True, ls=":", alpha=0.5)
        axp = axv.twiny()
        axp.plot(dpes, zs, marker="s", color="#C53030", ls="--", lw=2.0, label="DPE Weibull [W/m²]")
        axp.set_xlabel("Densité de Puissance Éolienne — Option B (W/m²)", color="#C53030", fontweight="bold")
        hv, lv = axv.get_legend_handles_labels(); hp, lp = axp.get_legend_handles_labels()
        axv.legend(hv + hp, lv + lp, loc="lower right", fontsize=8.5)
        axv.set_title("Profil Vertical au Point Sélectionné (10 m à 150 m)", fontweight="bold", fontsize=10.2, pad=14)
        fig2.tight_layout(); st.pyplot(fig2); plt.close(fig2)

with tab3:
    st.subheader("📑 Évaluation Multi-Points en Lot (N'importe quels sites du Bénin)")
    exemple_df = pd.DataFrame([
        {"Nom": "Site_Seme_Podji", "Latitude": 6.3667, "Longitude": 2.6167},
        {"Nom": "Site_Ouidah_Plage", "Latitude": 6.3300, "Longitude": 2.0850},
        {"Nom": "Site_Grand_Popo", "Latitude": 6.2833, "Longitude": 1.8167},
        {"Nom": "Site_Parakou_Nord", "Latitude": 9.3800, "Longitude": 2.6300},
    ])
    up = st.file_uploader("Importer un fichier CSV de sites (colonnes : Nom, Latitude, Longitude)", type=["csv"])
    df_in = pd.read_csv(up, sep=None, engine="python") if up is not None else exemple_df

    if {"Latitude", "Longitude"}.issubset(df_in.columns):
        rows_out = []
        for idx, r in df_in.iterrows():
            nom_s = str(r["Nom"]) if "Nom" in df_in.columns else f"Point_{idx + 1}"
            s_lat, s_lon = float(r["Latitude"]), float(r["Longitude"])
            sim = simuler_site(s_lat, s_lon, z_hub, turbine_key, nb_turbines, pertes_pct, scenario_key, catalog, geojson_benin)
            rows_out.append({
                "Site": nom_s, "Département": sim["dept"],
                "Lat (°N)": round(s_lat, 4), "Lon (°E)": round(s_lon, 4),
                f"V_{z_hub}m (m/s)": round(sim["v_proj"], 2),
                f"DPE_{z_hub}m (W/m²)": round(sim["dpe"], 1),
                "k(z)": round(sim["k_z"], 2),
                "FC net (%)": round(sim["fc_net"], 1),
                "AEP net (MWh/an)": round(sim["aep_parc"], 1),
                "CO₂ évité (t/an)": round(sim["co2_evite"], 1),
                "Qualification": sim["classe_site"],
            })
        df_res_lot = pd.DataFrame(rows_out)
        st.dataframe(df_res_lot, use_container_width=True, hide_index=True)

        buf_lot = io.StringIO()
        df_res_lot.to_csv(buf_lot, index=False, sep=";")
        st.download_button(
            label="📥 Télécharger les résultats Multi-Sites (CSV)",
            data=buf_lot.getvalue().encode("utf-8-sig"),
            file_name=f"Evaluation_MultiSites_Benin_{z_hub}m.csv",
            mime="text/csv",
        )
    else:
        st.error("Le fichier CSV doit contenir au minimum les colonnes `Latitude` et `Longitude`.")

with tab4:
    st.subheader("🏛️ Bilan Énergétique Harmonisé des 12 Départements à 120 m (Option B)")
    st.dataframe(
        DEPARTEMENTS_120M[["Rang", "Département", "Zone", "V120m (m/s)", "k120", "DPE120m (W/m²)", "σ_mod (m/s)", "Vocation"]],
        use_container_width=True, hide_index=True,
    )
    st.info(
        "Note méthodologique : toutes les densités de puissance à 120 m sont harmonisées selon la loi de Weibull "
        "avec facteur de forme k(z) calibré sur le mât météorologique de 120 m du Port Autonome de Cotonou "
        "(Option B : Littoral = 162,4 W/m² à k = 3,05, cohérent avec les 181,6 W/m² mesurés au PAC)."
    )
