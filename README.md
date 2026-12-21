# 🌬️ Atlas Éolien National & Simulateur de Préfaisabilité — Bénin (2000–2060)

Application Web interactive développée dans le cadre du Mémoire de Master en **Énergies Renouvelables et Systèmes Énergétiques (ERSE)** — Université d'Abomey-Calavi (UAC, République du Bénin).

* **Auteur :** CHABI GUIYA Orou Séko Idelphonse (12ᵉ Promotion)
* **Supervision :** Dr (MC) KOTO N'GOBI Gabin (FAST/UAC) & Dr DONNOU Venance
* **Application en ligne :** https://atlas-eolien-benin.streamlit.app

## Méthodologie & Données certifiées
* **Fusion multi-sources (2000–2024) :** 381 885 observations trihoraires valides (complétude 87,12 %) sur les 6 stations synoptiques de Météo Bénin + 13 prédicteurs ERA5.
* **Modèle Final Retenu :** Ensemble Hybride (**50 % Random Forest + 50 % XGBoost**), validé sans fuite temporelle sur 2020–2024 ($R^2 = 0{,}682$, $\text{RMSE} = 0{,}894\text{ m/s}$).
* **Validation externe en altitude :** Mât météorologique de 120 m du Port Autonome de Cotonou ($\alpha = 0{,}198$, $\text{RMSE} = 0{,}444\text{ m/s}$, $R = 0{,}983$).
* **Harmonisation DPE (Option B) :** Intégration Weibull à paramètre de forme $k(z)$ variable avec l'altitude (Justus & Mikhail), donnant $162{,}4\text{ W/m}^2$ dans le Littoral à 120 m.
* **Simulations & Prospective :** 5 aérogénérateurs Classe IEC IIIB/S (jusqu'à $9\,065\text{ MWh/an}$ nets dans le Littoral) et projections CMIP6 (ensemble de 5 GCM, Delta-Change) aux horizons 2030 (PONADER) et 2060 (Vision Bénin 2060 Alafia).

## Lancement local
```bash
pip install -r requirements.txt
streamlit run app.py
```
