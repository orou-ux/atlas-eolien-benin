# Data Dictionary — National Wind Energy Atlas of Benin (2000–2060)

Ce dossier `data/` regroupe les jeux de données géospatiaux et tabulaires normalisés (WGS 84 / EPSG:4326) alimentant l'application Web **Atlas Éolien National du Bénin**.

## 1. Couches Raster GeoTIFF (Modèle Final Hybride 50 % RF + 50 % XGBoost, compression LZW)
* **Vitesses moyennes du vent (m/s) :** `10 m`, `20 m`, `53 m`, `86 m`, `120 m`, `150 m`
* **Densités de Puissance Éolienne — Weibull Option B (W/m²) :** `10 m`, `20 m`, `53 m`, `86 m`, `120 m`, `150 m`
* **Dispersion spatiale inter-modèles $\sigma_{\text{modèles}}$ (m/s) :** écart-type entre Random Forest, Gradient Boosting et XGBoost.
* **Projections climatiques CMIP6 (5 GCM, Delta-Change) :** `2030 SSP2-4.5`, `2060 SSP2-4.5`, `2060 SSP5-8.5` et anomalie $\Delta V$ à `120 m`.

## 2. Couche Vecteur Officielle (GeoJSON)
* `benin_departements.geojson` : limites administratives officielles des **12 départements de la République du Bénin** (WGS 84 / EPSG:4326).

## 3. Tables de Référence Certifiées (CSV, séparateur `;`, UTF-8)
* `Bilan_12_Departements_OptionB_120m.csv` : bilan énergétique harmonisé des 12 départements à 120 m.
* `Projections_CMIP6_12_Departements_120m.csv` : projections 2030 & 2060 (Vitesse, DPE et AEP net Vestas V150-4,2 MW).
* `Tableau_4_3_Stations_Harmonise_OptionB.csv` : climatologie et paramètres Weibull aux 6 stations Météo Bénin.
* `Tableau_A1_1_Importance_13_Predicteurs_Hybride.csv` : hiérarchie hors-échantillon par permutation des 13 prédicteurs ERA5.
* `Validation_Externe_PAC_120m.csv` : métriques de calibration sur le mât météorologique de 120 m du Port Autonome de Cotonou.
* `Referentiel_Turbines_IEC_IIIB.csv` : caractéristiques techniques des 5 aérogénérateurs Classe IEC IIIB / S.
* `metadata_ISO19115.json` : métadonnées géospatiales internationales (norme ISO 19115).
