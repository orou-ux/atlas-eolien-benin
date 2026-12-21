# -*- coding: utf-8 -*-
"""
ATLAS ÉOLIEN NATIONAL & SIMULATEUR DE PRÉFAISABILITÉ — BÉNIN (2000–2060)
========================================================================
Application Web interactive autonome (Streamlit / Folium) alignée à 100 %
avec les résultats définitifs du mémoire :
  - Modèle Final Hybride (50 % Random Forest + 50 % XGBoost)
  - Validation externe au mât de 120 m du Port Autonome de Cotonou (α = 0,198)
  - Harmonisation Densité de Puissance Éolienne : Weibull k(z) (Option B)
  - 5 aérogénérateurs modernes Classe IEC IIIB / S
  - Projections climatiques CMIP6 (ensemble 5 GCM, méthode Delta-Change)
  - Fond de carte OpenStreetMap (sans clé API) + Couche Atlas Éolien du Bénin
"""

import io
import base64
import numpy as np
import pandas as pd
from scipy.special import gamma
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.path import Path as MplPath
import streamlit as st
import folium
from streamlit_folium import st_folium

# ==============================================================================
# 1. CONFIGURATION DE LA PAGE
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
            padding: 1.2rem 1.6rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 1.2rem;
            border-bottom: 4px solid #0D9488;
        }
        .main-header h1 { color: white; font-size: 1.65rem; margin: 0 0 0.3rem 0; }
        .main-header p { color: #CBE1F5; font-size: 0.95rem; margin: 0; }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E0;
            border-left: 4px solid #0D9488;
            padding: 0.75rem 0.9rem;
            border-radius: 8px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. DONNÉES DE RÉFÉRENCE CERTIFIÉES & CONTOUR DU BÉNIN (WGS 84)
# ==============================================================================
# Contour géographique simplifié mais fidèle de la République du Bénin (lon, lat)
BENIN_POLY_LONLAT = [
    (1.63, 6.24), (1.82, 6.28), (2.09, 6.32), (2.38, 6.35), (2.63, 6.37), (2.71, 6.38),
    (2.74, 6.65), (2.72, 6.95), (2.75, 7.25), (2.72, 7.60), (2.76, 7.95), (2.71, 8.35),
    (2.73, 8.75), (2.74, 9.05), (3.00, 9.15), (3.22, 9.45), (3.42, 9.75), (3.60, 10.05),
    (3.75, 10.35), (3.84, 10.65), (3.65, 10.95), (3.55, 11.30), (3.35, 11.65), (3.15, 11.95),
    (2.85, 12.28), (2.60, 12.40), (2.40, 12.25), (2.25, 11.95), (2.10, 11.65), (1.80, 11.45),
    (1.50, 11.35), (1.20, 11.20), (0.95, 11.00), (0.78, 10.70), (0.80, 10.40), (1.05, 10.20),
    (1.30, 10.00), (1.38, 9.65), (1.50, 9.30), (1.60, 8.95), (1.62, 8.55), (1.62, 8.15),
    (1.63, 7.75), (1.63, 7.35), (1.60, 7.00), (1.66, 6.65), (1.63, 6.24)
]
BENIN_POLY_LATLON = [(lat, lon) for lon, lat in BENIN_POLY_LONLAT]

STATIONS = pd.DataFrame([
    {"Station": "Cotonou Aéroport", "Dept": "Littoral",   "Lat": 6.35,  "Lon": 2.38, "V10": 3.94, "Alpha": 0.198, "k10": 2.50, "Rho": 1.172, "Sigma": 0.102, "Zone": "Côtière (Sud)"},
    {"Station": "Bohicon",          "Dept": "Zou",        "Lat": 7.17,  "Lon": 2.07, "V10": 1.62, "Alpha": 0.247, "k10": 1.35, "Rho": 1.157, "Sigma": 0.103, "Zone": "Transition (Centre)"},
    {"Station": "Savè",             "Dept": "Collines",   "Lat": 8.03,  "Lon": 2.48, "V10": 1.55, "Alpha": 0.268, "k10": 1.23, "Rho": 1.148, "Sigma": 0.130, "Zone": "Transition (Centre)"},
    {"Station": "Parakou Aéroport", "Dept": "Borgou",     "Lat": 9.35,  "Lon": 2.62, "V10": 2.15, "Alpha": 0.267, "k10": 1.44, "Rho": 1.130, "Sigma": 0.194, "Zone": "Septentrionale"},
    {"Station": "Natitingou",       "Dept": "Atacora",    "Lat": 10.32, "Lon": 1.38, "V10": 1.48, "Alpha": 0.253, "k10": 1.31, "Rho": 1.122, "Sigma": 0.083, "Zone": "Septentrionale"},
    {"Station": "Kandi Aéroport",   "Dept": "Alibori",    "Lat": 11.13, "Lon": 2.94, "V10": 1.62, "Alpha": 0.196, "k10": 1.27, "Rho": 1.130, "Sigma": 0.082, "Zone": "Septentrionale"},
])

DEPARTEMENTS_120M = pd.DataFrame([
    {"Rang": 1,  "Département": "Littoral",   "Zone": "Côtière (Sud)",       "Lat": 6.37, "Lon": 2.42, "V120m (m/s)": 5.84, "k120": 3.05, "DPE120m (W/m²)": 162.4, "σ_mod (m/s)": 0.102, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 2,  "Département": "Ouémé",      "Zone": "Côtière (Sud)",       "Lat": 6.50, "Lon": 2.62, "V120m (m/s)": 5.31, "k120": 2.85, "DPE120m (W/m²)": 126.7, "σ_mod (m/s)": 0.140, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 3,  "Département": "Mono",       "Zone": "Côtière (Sud)",       "Lat": 6.30, "Lon": 1.82, "V120m (m/s)": 5.10, "k120": 2.75, "DPE120m (W/m²)": 114.8, "σ_mod (m/s)": 0.104, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 4,  "Département": "Atlantique", "Zone": "Côtière (Sud)",       "Lat": 6.40, "Lon": 2.15, "V120m (m/s)": 5.00, "k120": 2.70, "DPE120m (W/m²)": 109.5, "σ_mod (m/s)": 0.132, "Vocation": "Grand éolien IEC IIIB"},
    {"Rang": 5,  "Département": "Plateau",    "Zone": "Transition (Centre)", "Lat": 7.10, "Lon": 2.65, "V120m (m/s)": 3.84, "k120": 1.95, "DPE120m (W/m²)":  64.5, "σ_mod (m/s)": 0.118, "Vocation": "Hybride éolien-solaire"},
    {"Rang": 6,  "Département": "Couffo",     "Zone": "Transition (Centre)", "Lat": 7.00, "Lon": 1.80, "V120m (m/s)": 3.76, "k120": 1.90, "DPE120m (W/m²)":  62.3, "σ_mod (m/s)": 0.136, "Vocation": "Hybride éolien-solaire"},
    {"Rang": 7,  "Département": "Borgou",     "Zone": "Septentrionale",      "Lat": 9.35, "Lon": 2.62, "V120m (m/s)": 3.35, "k120": 1.75, "DPE120m (W/m²)":  47.0, "σ_mod (m/s)": 0.194, "Vocation": "Petit éolien / pompage"},
    {"Rang": 8,  "Département": "Zou",        "Zone": "Transition (Centre)", "Lat": 7.17, "Lon": 2.07, "V120m (m/s)": 3.28, "k120": 1.65, "DPE120m (W/m²)":  48.6, "σ_mod (m/s)": 0.103, "Vocation": "Petit éolien / pompage"},
    {"Rang": 9,  "Département": "Atacora",    "Zone": "Septentrionale",      "Lat": 10.32,"Lon": 1.38, "V120m (m/s)": 3.27, "k120": 1.60, "DPE120m (W/m²)":  48.7, "σ_mod (m/s)": 0.083, "Vocation": "Micro-sites de crête"},
    {"Rang": 10, "Département": "Alibori",    "Zone": "Septentrionale",      "Lat": 11.13,"Lon": 2.94, "V120m (m/s)": 3.09, "k120": 1.55, "DPE120m (W/m²)":  43.2, "σ_mod (m/s)": 0.082, "Vocation": "Petit éolien / pompage"},
    {"Rang": 11, "Département": "Donga",      "Zone": "Septentrionale",      "Lat": 9.70, "Lon": 1.67, "V120m (m/s)": 2.93, "k120": 1.55, "DPE120m (W/m²)":  37.0, "σ_mod (m/s)": 0.098, "Vocation": "Solaire PV prioritaire"},
    {"Rang": 12, "Département": "Collines",   "Zone": "Transition (Centre)", "Lat": 8.03, "Lon": 2.48, "V120m (m/s)": 2.69, "k120": 1.50, "DPE120m (W/m²)":  30.4, "σ_mod (m/s)": 0.130, "Vocation": "Solaire PV prioritaire"},
])

TURBINES = {
    "Vestas V150-4,2 MW (IEC IIIB)": {"P_nom": 4200.0, "v_in": 2.5, "v_rat": 9.8,  "v_out": 22.5, "rotor": 150, "classe": "IEC IIIB"},
    "Siemens SG 3.4-132 (IEC IIIB)": {"P_nom": 3400.0, "v_in": 2.5, "v_rat": 10.0, "v_out": 25.0, "rotor": 132, "classe": "IEC IIIB"},
    "Nordex N117/2400 (IEC III)":    {"P_nom": 2400.0, "v_in": 2.5, "v_rat": 10.5, "v_out": 20.0, "rotor": 117, "classe": "IEC III"},
    "EWT DW61-900 kW (IEC IIIB)":    {"P_nom":  900.0, "v_in": 2.5, "v_rat": 10.0, "v_out": 25.0, "rotor":  61, "classe": "IEC IIIB"},
    "Petit Éolien Hybride 50 kW (S)":{"P_nom":   50.0, "v_in": 2.0, "v_rat": 9.0,  "v_out": 25.0, "rotor":  18, "classe": "IEC S"},
}

SCENARIOS_CMIP6 = {
    "Référence (2000–2024)":              {"d_sud": 0.000, "d_cen": 0.000, "d_nor": 0.000, "sig_pct": 0.000},
    "Horizon 2030 — SSP2-4.5 (PONADER)":  {"d_sud": 0.013, "d_cen": 0.008, "d_nor": 0.005, "sig_pct": 0.009},
    "Horizon 2060 — SSP2-4.5 (Alafia)":   {"d_sud": 0.028, "d_cen": 0.017, "d_nor": 0.011, "sig_pct": 0.014},
    "Horizon 2060 — SSP5-8.5 (Forçage+)": {"d_sud": 0.045, "d_cen": 0.026, "d_nor": 0.018, "sig_pct": 0.020},
}

FACTEUR_CO2 = 0.58  # tCO2 / MWh


# ==============================================================================
# 3. MOTEUR PHYSIQUE & GÉNÉRATEUR DE GRILLE ATLAS DU BÉNIN
# ==============================================================================
def interpoler_site(lat, lon):
    d2 = (STATIONS["Lat"] - lat) ** 2 + (STATIONS["Lon"] - lon) ** 2
    if d2.min() < 1e-6:
        idx = d2.idxmin()
        row = STATIONS.loc[idx]
        return float(row["V10"]), float(row["Alpha"]), float(row["k10"]), float(row["Rho"]), float(row["Sigma"])
    w = 1.0 / (d2 ** 1.35)
    w = w / w.sum()
    return (
        float((w * STATIONS["V10"]).sum()),
        float((w * STATIONS["Alpha"]).sum()),
        float((w * STATIONS["k10"]).sum()),
        float((w * STATIONS["Rho"]).sum()),
        float((w * STATIONS["Sigma"]).sum()),
    )


def facteur_cmip6(lat, scenario_key):
    sc = SCENARIOS_CMIP6[scenario_key]
    lats_n = np.array([6.20, 7.10, 8.30, 10.00, 12.60])
    vals_n = np.array([sc["d_sud"], sc["d_sud"], sc["d_cen"], sc["d_nor"], sc["d_nor"]])
    return float(np.interp(lat, lats_n, vals_n)), sc["sig_pct"]


def simuler_site(lat, lon, z_hub, turbine_key, nb_turbines, pertes_pct, scenario_key):
    v10, alpha, k10, rho, sigma_mod = interpoler_site(lat, lon)
    delta_cmip6, sig_cmip6_pct = facteur_cmip6(lat, scenario_key)

    v_ref = v10 * ((z_hub / 10.0) ** alpha)
    v_proj = v_ref * (1.0 + delta_cmip6)
    sigma_cmip6 = v_proj * sig_cmip6_pct

    k_z = k10 * (1.0 + 0.088 * np.log(max(z_hub, 10.0) / 10.0))
    c_z = v_proj / gamma(1.0 + 1.0 / k_z)
    dpe = 0.5 * rho * (c_z ** 3) * gamma(1.0 + 3.0 / k_z)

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
        "v10": v10, "alpha": alpha, "rho": rho, "sigma_mod": sigma_mod,
        "v_ref": v_ref, "v_proj": v_proj, "delta_pct": delta_cmip6 * 100.0,
        "sigma_cmip6": sigma_cmip6, "k_z": k_z, "c_z": c_z, "dpe": dpe,
        "aep_1": aep_1, "aep_parc": aep_parc, "fc_net": fc_net, "co2_evite": co2_evite,
        "vg": vg, "pdf": pdf, "p_curve": p_curve, "turb": turb,
    }


@st.cache_data(show_spinner=False)
def calculer_grille_atlas(z_hub, scenario_key, nx=130, ny=220):
    """Calcule la grille spatiale continue (Vitesse & DPE Option B) masquée sur le Bénin."""
    lon_min, lon_max = 0.75, 3.88
    lat_min, lat_max = 6.20, 12.45
    lons = np.linspace(lon_min, lon_max, nx)
    lats = np.linspace(lat_min, lat_max, ny)
    LON, LAT = np.meshgrid(lons, lats)

    # Masque exact polygone Bénin
    pts = np.column_stack([LON.ravel(), LAT.ravel()])
    mask = MplPath(BENIN_POLY_LONLAT).contains_points(pts).reshape(LON.shape)

    # Interpolation IDW vectorisée sur les 6 stations
    st_lat = STATIONS["Lat"].values[:, None, None]
    st_lon = STATIONS["Lon"].values[:, None, None]
    d2 = (LAT[None, :, :] - st_lat) ** 2 + (LON[None, :, :] - st_lon) ** 2 + 1e-6
    w = 1.0 / (d2 ** 1.35)
    w /= w.sum(axis=0, keepdims=True)

    V10 = (w * STATIONS["V10"].values[:, None, None]).sum(axis=0)
    ALPHA = (w * STATIONS["Alpha"].values[:, None, None]).sum(axis=0)
    K10 = (w * STATIONS["k10"].values[:, None, None]).sum(axis=0)
    RHO = (w * STATIONS["Rho"].values[:, None, None]).sum(axis=0)

    # Anomalie CMIP6 en latitude
    sc = SCENARIOS_CMIP6[scenario_key]
    DELTA = np.interp(LAT, [6.20, 7.10, 8.30, 10.00, 12.60], [sc["d_sud"], sc["d_sud"], sc["d_cen"], sc["d_nor"], sc["d_nor"]])

    VZ = V10 * ((z_hub / 10.0) ** ALPHA) * (1.0 + DELTA)
    KZ = K10 * (1.0 + 0.088 * np.log(max(z_hub, 10.0) / 10.0))
    CZ = VZ / gamma(1.0 + 1.0 / KZ)
    DPE = 0.5 * RHO * (CZ ** 3) * gamma(1.0 + 3.0 / KZ)

    VZ_masked = np.where(mask, VZ, np.nan)
    DPE_masked = np.where(mask, DPE, np.nan)
    return LON, LAT, VZ_masked, DPE_masked, [[lat_min, lon_min], [lat_max, lon_max]]


def grille_vers_rgba_b64(grid, cmap_name="YlOrRd"):
    """Convertit une grille 2D (avec NaN hors Bénin) en image PNG transparente base64 pour Folium."""
    vmin = float(np.nanpercentile(grid, 2))
    vmax = float(np.nanpercentile(grid, 98))
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(cmap_name)
    rgba = cmap(norm(np.flipud(grid)))
    rgba[np.isnan(np.flipud(grid)), 3] = 0.0  # Transparent hors Bénin
    rgba[~np.isnan(np.flipud(grid)), 3] = 0.72

    buf = io.BytesIO()
    plt.imsave(buf, rgba, format="png")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}", vmin, vmax


# ==============================================================================
# 4. INTERFACE UTILISATEUR (EN-TÊTE + BARRE LATÉRALE)
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🌬️ Atlas Éolien National & Simulateur de Préfaisabilité — Bénin (2000–2060)</h1>
        <p>Modèle Final Hybride (50 % RF + 50 % XGBoost) • Validation Mât PAC 120 m (α = 0,198) • Weibull k(z) Option B • Projections CMIP6 (5 GCM)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "lat" not in st.session_state:
    st.session_state.lat = 6.37
if "lon" not in st.session_state:
    st.session_state.lon = 2.42

with st.sidebar:
    st.header("⚙️ Paramètres du Projet")

    preset = st.selectbox(
        "📍 Site rapide (Département)",
        ["Personnalisé (clic carte / GPS)"] + DEPARTEMENTS_120M["Département"].tolist(),
        index=0,
    )
    if preset != "Personnalisé (clic carte / GPS)":
        r_dep = DEPARTEMENTS_120M[DEPARTEMENTS_120M["Département"] == preset].iloc[0]
        st.session_state.lat = float(r_dep["Lat"])
        st.session_state.lon = float(r_dep["Lon"])

    col_lat, col_lon = st.columns(2)
    lat = col_lat.number_input("Latitude (°N)", min_value=6.15, max_value=12.45, value=float(st.session_state.lat), step=0.05, format="%.2f")
    lon = col_lon.number_input("Longitude (°E)", min_value=0.75, max_value=3.85, value=float(st.session_state.lon), step=0.05, format="%.2f")
    st.session_state.lat, st.session_state.lon = lat, lon

    st.divider()
    z_hub = st.slider("📏 Hauteur de moyeu (m)", min_value=10, max_value=150, value=120, step=5)
    couche_atlas = st.radio("🗺️ Couche Atlas sur la carte", ["Vitesse du vent (m/s)", "Densité de Puissance (W/m²)"], index=0)
    turbine_key = st.selectbox("🌀 Aérogénérateur (IEC IIIB / S)", list(TURBINES.keys()), index=0)
    nb_turbines = st.number_input("🔢 Nombre d'éoliennes", min_value=1, max_value=100, value=1, step=1)
    pertes_pct = st.slider("📉 Pertes techniques globales (%)", min_value=0, max_value=25, value=10, step=1)

    st.divider()
    scenario_key = st.selectbox("🌍 Scénario climatique CMIP6", list(SCENARIOS_CMIP6.keys()), index=0)

    st.caption(
        "Mémoire Master ERSE (UAC) — CHABI GUIYA Orou Séko Idelphonse\n"
        "Sources : Météo Bénin (2000–2024), ERA5, Mât PAC 120 m & CMIP6."
    )

res = simuler_site(lat, lon, z_hub, turbine_key, nb_turbines, pertes_pct, scenario_key)
LON, LAT, VZ_grid, DPE_grid, img_bounds = calculer_grille_atlas(z_hub, scenario_key)

# ==============================================================================
# 5. INDICATEURS CLÉS (5 KPI)
# ==============================================================================
k1, k2, k3, k4, k5 = st.columns(5)
delta_lbl = f"+{res['delta_pct']:.1f} % vs Réf." if res["delta_pct"] > 0 else "Climatologie 2000–2024"
unc_lbl = f"±{res['sigma_cmip6']:.2f} m/s" if res["sigma_cmip6"] > 0 else f"σ_mod = {res['sigma_mod']:.3f}"

k1.metric("Vitesse projetée", f"{res['v_proj']:.2f} m/s", f"{delta_lbl} ({unc_lbl})")
k2.metric("DPE Weibull (Option B)", f"{res['dpe']:.1f} W/m²", f"k({z_hub}m) = {res['k_z']:.2f}")
k3.metric("Facteur de charge net", f"{res['fc_net']:.1f} %", f"Pertes : {pertes_pct} %")
k4.metric(f"AEP net ({nb_turbines} turb.)", f"{res['aep_parc']:,.0f} MWh/an".replace(",", " "), f"{res['aep_1']:,.0f} MWh/turb.".replace(",", " "))
k5.metric("CO₂ évité", f"{res['co2_evite']:,.0f} t/an".replace(",", " "), "0,58 tCO₂/MWh")

# ==============================================================================
# 6. ONGLETS PRINCIPAUX (4 ONGLETS COMPLETS)
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Carte Interactive & Atlas du Bénin",
    "🖼️ Cartes Atlas Haute Définition (PNG)",
    "📊 Courbe Weibull & Profil Vertical",
    "🏛️ Classement des 12 Départements",
])

with tab1:
    col_map, col_info = st.columns([1.65, 1.0])
    with col_map:
        # OpenStreetMap (100 % gratuit, sans clé API) + Vue Satellite Esri
        m = folium.Map(location=[9.30, 2.30], zoom_start=7, tiles="OpenStreetMap")
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery",
            name="Vue Satellite (Esri)",
            overlay=False,
            control=True,
        ).add_to(m)

        # Couche Atlas Éolien colorée superposée sur le Bénin
        grid_sel = VZ_grid if "Vitesse" in couche_atlas else DPE_grid
        img_url, vmin_c, vmax_c = grille_vers_rgba_b64(grid_sel, cmap_name="YlOrRd")
        folium.raster_layers.ImageOverlay(
            name=f"Atlas Éolien — {couche_atlas} ({z_hub} m)",
            image=img_url,
            bounds=img_bounds,
            opacity=0.75,
            interactive=False,
            zindex=2,
        ).add_to(m)

        # Contour officiel du Bénin
        folium.PolyLine(
            locations=BENIN_POLY_LATLON,
            color="#1B365D",
            weight=2.5,
            opacity=0.95,
            tooltip="Frontière de la République du Bénin",
        ).add_to(m)

        # 6 stations synoptiques
        for _, st_row in STATIONS.iterrows():
            folium.CircleMarker(
                location=[st_row["Lat"], st_row["Lon"]],
                radius=6,
                color="#1B365D",
                fill=True,
                fill_color="#0D9488",
                fill_opacity=0.9,
                popup=f"<b>{st_row['Station']}</b><br>V10m = {st_row['V10']:.2f} m/s<br>α = {st_row['Alpha']:.3f}",
                tooltip=st_row["Station"],
            ).add_to(m)

        # Marqueur du site sélectionné
        folium.Marker(
            location=[lat, lon],
            popup=f"<b>Site sélectionné</b><br>Lat: {lat:.2f}°N | Lon: {lon:.2f}°E<br>V({z_hub}m) = {res['v_proj']:.2f} m/s<br>DPE = {res['dpe']:.1f} W/m²",
            tooltip="Site de simulation",
            icon=folium.Icon(color="red", icon="wind", prefix="fa"),
        ).add_to(m)

        folium.LayerControl(collapsed=False).add_to(m)

        map_data = st_folium(m, height=500, width=None)
        if map_data and map_data.get("last_clicked"):
            clat = round(map_data["last_clicked"]["lat"], 2)
            clon = round(map_data["last_clicked"]["lng"], 2)
            if 6.15 <= clat <= 12.45 and 0.75 <= clon <= 3.85:
                if (clat != st.session_state.lat) or (clon != st.session_state.lon):
                    st.session_state.lat = clat
                    st.session_state.lon = clon
                    st.rerun()

        unit_lbl = "m/s" if "Vitesse" in couche_atlas else "W/m²"
        st.caption(f"Échelle couleur Atlas ({couche_atlas} à {z_hub} m) : Jaune clair ({vmin_c:.1f} {unit_lbl}) → Rouge foncé ({vmax_c:.1f} {unit_lbl}). Cliquez n'importe où sur le Bénin pour simuler un site.")

    with col_info:
        st.subheader("📋 Fiche Technique du Site")
        fiche_df = pd.DataFrame([
            ("Coordonnées GPS", f"{lat:.2f}°N, {lon:.2f}°E"),
            ("Hauteur de moyeu (z)", f"{z_hub} m"),
            ("Scénario climatique", scenario_key),
            ("Vitesse à 10 m (réf.)", f"{res['v10']:.2f} m/s"),
            ("Cisaillement vertical (α)", f"{res['alpha']:.3f}"),
            ("Masse volumique air (ρ)", f"{res['rho']:.3f} kg/m³"),
            ("Weibull k(z) / c(z)", f"k = {res['k_z']:.2f}  |  c = {res['c_z']:.2f} m/s"),
            ("Aérogénérateur", turbine_key),
            ("Puissance parc installé", f"{res['turb']['P_nom'] * nb_turbines / 1000:.2f} MW ({nb_turbines} × {res['turb']['P_nom']/1000:.2f} MW)"),
            ("Productible net (AEP)", f"{res['aep_parc']:,.1f} MWh/an".replace(",", " ")),
            ("Facteur de charge net", f"{res['fc_net']:.1f} %"),
            ("Émissions CO₂ évitées", f"{res['co2_evite']:,.1f} tCO₂/an".replace(",", " ")),
        ], columns=["Paramètre", "Valeur"])
        st.dataframe(fiche_df, use_container_width=True, hide_index=True)

        csv_buf = io.StringIO()
        fiche_df.to_csv(csv_buf, index=False, sep=";")
        st.download_button(
            label="📥 Télécharger la Fiche de Préfaisabilité (CSV)",
            data=csv_buf.getvalue().encode("utf-8-sig"),
            file_name=f"Fiche_Prefaisabilite_Benin_{lat:.2f}N_{lon:.2f}E_{z_hub}m.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab2:
    st.subheader(f"🖼️ Atlas Éolien du Bénin à {z_hub} m — {scenario_key}")
    fig_at, (ax_v, ax_p) = plt.subplots(1, 2, figsize=(11.5, 6.8), dpi=150)
    poly_x = [p[0] for p in BENIN_POLY_LONLAT]
    poly_y = [p[1] for p in BENIN_POLY_LONLAT]

    for ax, grid, titre, unite in [
        (ax_v, VZ_grid, f"Vitesse Moyenne du Vent à {z_hub} m", "Vitesse (m/s)"),
        (ax_p, DPE_grid, f"Densité de Puissance (Weibull Option B) à {z_hub} m", "DPE (W/m²)"),
    ]:
        ax.set_facecolor("#EAF4FB")
        im = ax.pcolormesh(LON, LAT, grid, cmap="YlOrRd", shading="auto")
        ax.plot(poly_x, poly_y, color="#111111", lw=1.6)
        ax.scatter(STATIONS["Lon"], STATIONS["Lat"], s=40, fc="white", ec="#1B365D", lw=1.4, zorder=5)
        for _, r_st in STATIONS.iterrows():
            ax.annotate(r_st["Station"].split()[0], (r_st["Lon"], r_st["Lat"]), xytext=(4, 4),
                        textcoords="offset points", fontsize=8.0, fontweight="bold", color="#111111")
        ax.scatter([lon], [lat], s=95, marker="*", fc="#0D9488", ec="black", lw=1.0, zorder=6, label="Site sélectionné")
        ax.set_title(titre, fontsize=11.0, fontweight="bold", color="#1B365D", pad=10)
        ax.set_xlabel("Longitude (°E)", fontweight="bold")
        ax.set_ylabel("Latitude (°N)", fontweight="bold")
        ax.set_xlim(0.65, 3.98)
        ax.set_ylim(6.05, 12.55)
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8.5)
        cbar = plt.colorbar(im, ax=ax, shrink=0.78, pad=0.03)
        cbar.set_label(unite, fontweight="bold")

    fig_at.suptitle(f"Atlas Éolien National du Bénin ({z_hub} m) — {scenario_key}", fontsize=13, fontweight="bold", y=0.98)
    fig_at.tight_layout(rect=[0, 0, 1, 0.95])
    st.pyplot(fig_at)

    png_buf = io.BytesIO()
    fig_at.savefig(png_buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig_at)
    st.download_button(
        label=f"📥 Télécharger la planche Atlas du Bénin à {z_hub} m (PNG 300 DPI)",
        data=png_buf.getvalue(),
        file_name=f"Atlas_Eolien_Benin_{z_hub}m.png",
        mime="image/png",
    )

with tab3:
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig1, ax1 = plt.subplots(figsize=(6.4, 4.3), dpi=120)
        ax1.fill_between(res["vg"], res["pdf"], color="#90CDF4", alpha=0.45)
        ax1.plot(res["vg"], res["pdf"], color="#1B365D", lw=2.2, label=f"Weibull f(v) — k={res['k_z']:.2f}, c={res['c_z']:.2f} m/s")
        ax1.axvline(res["v_proj"], color="#0D9488", ls="--", lw=1.6, label=f"Vitesse moyenne ({res['v_proj']:.2f} m/s)")
        ax1.set_xlabel("Vitesse du vent à hauteur de moyeu (m/s)", fontweight="bold")
        ax1.set_ylabel("Densité de probabilité f(v)", color="#1B365D", fontweight="bold")
        ax1.set_xlim(0, 22)
        ax1.grid(True, ls=":", alpha=0.5)

        ax2 = ax1.twinx()
        ax2.plot(res["vg"], res["p_curve"] / 1000.0, color="#D97706", lw=2.2, label=f"Puissance {turbine_key.split('(')[0].strip()}")
        ax2.set_ylabel("Puissance électrique (MW)", color="#D97706", fontweight="bold")
        ax2.set_ylim(0, res["turb"]["P_nom"] / 1000.0 * 1.15)

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0)
        ax1.set_title(f"Distribution de Weibull & Courbe de Puissance à {z_hub} m", fontweight="bold", fontsize=10.5)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with col_g2:
        zs = np.array([10, 20, 53, 86, 120, 150], dtype=float)
        delta_c, _ = facteur_cmip6(lat, scenario_key)
        vs = res["v10"] * ((zs / 10.0) ** res["alpha"]) * (1.0 + delta_c)
        ks = (res["k_z"] / (1.0 + 0.088 * np.log(max(z_hub, 10.0) / 10.0))) * (1.0 + 0.088 * np.log(zs / 10.0))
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

        hv, lv = axv.get_legend_handles_labels()
        hp, lp = axp.get_legend_handles_labels()
        axv.legend(hv + hp, lv + lp, loc="lower right", fontsize=8.5)
        axv.set_title("Profil Vertical Extrapolé (10 m à 150 m)", fontweight="bold", fontsize=10.5, pad=14)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

with tab4:
    st.subheader("🏛️ Bilan Énergétique Harmonisé des 12 Départements à 120 m (Option B)")
    st.dataframe(
        DEPARTEMENTS_120M[["Rang", "Département", "Zone", "V120m (m/s)", "k120", "DPE120m (W/m²)", "σ_mod (m/s)", "Vocation"]],
        use_container_width=True,
        hide_index=True,
    )
    st.info(
        "Note méthodologique : toutes les densités de puissance à 120 m sont harmonisées selon la loi de Weibull "
        "avec facteur de forme k(z) calibré sur le mât météorologique de 120 m du Port Autonome de Cotonou "
        "(Option B : Littoral = 162,4 W/m² à k = 3,05, cohérent avec les 181,6 W/m² mesurés au PAC)."
    )
