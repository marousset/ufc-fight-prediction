# 🥊 UFC Fight Predictor & Value Betting

Application web de prédiction de combats UFC et de détection de *Value Bets*, propulsée par un modèle hybride **Machine Learning** (XGBoost + Régression Logistique), déployée sur **Streamlit Community Cloud** et mise à jour automatiquement chaque dimanche via **GitHub Actions**.

🌐 **Démo en ligne :** [https://ufc-fight-prediction-app.streamlit.app/](https://ufc-fight-prediction-app.streamlit.app/)

---

## ✨ Fonctionnalités de l'application

L'interface Streamlit (`app.py`) est structurée en **3 onglets** :

1. **⚔️ Duel & Value Bet**
   - Probabilités de victoire issues de l'ensemble **85 % XGBoost + 15 % Régression Logistique**.
   - Scénarios conjoints **Vainqueur × Méthode** (**KO/TKO**, **Soumission**, **Décision**) selon le format (`3` ou `5` rounds).
   - Calculateur de **Value Bet** après retrait de la marge bookmaker (*vig*), avec seuils d'Edge et de cote max configurables.
   - Dimensionnement des mises via le **critère de Kelly fractionné** plafonné (par défaut `25 % Kelly`, plafond `5 %` de la bankroll).
   - **Garde-fous cas limites :** détection des **débutants UFC** (désactivation automatique du signal *Value Bet*) et des **changements de catégorie de poids**.
   - Encadré d'explicabilité (**« Pourquoi ce résultat ? »**) et comparatif pré-combat complet.
2. **📋 Soirée Complète (Carte UFC)**
   - Analyse par lot d'une carte entière au format `Combattant A vs Combattant B[:5][@coteA/coteB]`.
   - Tableau trié automatiquement par **Edge décroissant** avec scénario principal et mise Kelly conseillée.
3. **📈 Performance & Coulisses**
   - Métriques de validation temporelle hors-échantillon, tableau de **ROI historique** et affichage automatique des graphiques stockés dans `reports/figures/` (SHAP, calibration, etc.).

---

## 🧠 Méthodologie & Pipeline ML

- **Prévention du *data leakage* :** tri chronologique strict (`date`, `fight_id`) et calcul des statistiques cumulées/glissantes **strictement avant chaque combat** (`shift(1)`).
- **Modèle vainqueur :** 19 variables différentielles (`A - B`) incluant l'Elo pré-combat, le physique (allonge, taille, âge), le taux de victoire et de finish récent (3 combats), la série active, les métriques de striking/lutte, le repos et l'opposition de garde (`Orthodox` vs `Southpaw`). Permutation aléatoire de 50 % des combats pour éliminer le biais du coin rouge.
- **Modèle méthode conditionnel :** 23 variables orientées *Vainqueur → Perdant* (historiques de victoires/défaites par méthode, défense, différentiels de volume, poids en lbs, division féminine et nombre de rounds).
- **Validation temporelle stricte :** entraînement sur les **6 028 combats antérieurs** et évaluation hors-échantillon sur les **1 516 combats les plus récents**.

| Indicateur (Modèle complet) | Score |
| :--- | :---: |
| **Accuracy Ensemble** | **63.4 %** (+8.0 pts vs baseline) |
| **Log-loss** | **0.6346** |
| **ROC-AUC** | **0.694** |
| **Accuracy Méthode** | **57.5 %** |

---

## ⚖️ Benchmark Elo (A/B test)

Trois stratégies de calcul Elo ont été comparées via `src/benchmark_elo.py` sur le même découpage temporel (80 % entraînement / 20 % test) avec des hyperparamètres identiques :

| Variante Elo | Accuracy | Log-loss *(plus bas = mieux)* | ROC-AUC | Brier *(plus bas = mieux)* |
| :--- | :---: | :---: | :---: | :---: |
| **1. `legacy` (Actuel — retenu)** | 0.630 | **0.6349** | **0.694** | **0.2222** |
| **2. `pure` (Sans bonus finish)** | **0.636** | 0.6362 | 0.693 | 0.2228 |
| **3. `weighted_norm` (Round + Catégorie)** | 0.632 | 0.6352 | **0.694** | 0.2224 |

**Décision :** maintien du mode **`legacy`** (`K=40` sur finish, `K=28` sur décision, `K=32` par défaut) par principe de parcimonie et pour sa meilleure calibration probabiliste (**Log-loss** et **Brier**), critère prioritaire pour le *Value Betting* et le dimensionnement de mise Kelly.

---

## 💹 Backtest Value Betting

Simulation à **mise fixe (`1u`)** avec une **cote décimale maximale ≤ 2.50** :

| Seuil Edge | Paris pris | Réussite | Cote moy. | Profit net | ROI | Drawdown Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **> +4.0 %** | 264 | 54.5 % | 1.98 | +12.03 u | +4.56 % | 11.12 u |
| **> +6.0 %** | 222 | 55.0 % | 1.98 | +12.40 u | +5.59 % | 8.90 u |
| **> +8.0 % (Défaut)** | 180 | 56.1 % | 2.00 | +16.80 u | +9.34 % | 9.65 u |
| **> +10.0 %** | 136 | 60.3 % | 2.02 | +24.46 u | +17.99 % | 5.00 u |
| **> +12.0 %** | 106 | 63.2 % | 2.04 | +26.40 u | +24.91 % | 3.46 u |

---

## 🔄 Automatisation Cloud (GitHub Actions)

Le workflow `.github/workflows/update_ufc.yml` assure une mise à jour autonome sans PC allumé :

- **Planification :** tous les **dimanches à 09h00 UTC** (10h00 en France en hiver, 11h00 en été).
- **Exécution manuelle :** disponible à tout moment via l'onglet **Actions → Mise à jour hebdomadaire UFC → Run workflow**.
- **Pipeline :** exécute `python -m src.update_data --retrain`, puis commit/push automatiquement les fichiers mis à jour (`data/raw/recent_fights.csv`, `data/processed/`, `reports/figures/`), ce qui déclenche le redéploiement sur Streamlit Community Cloud.

---

## 📁 Structure du projet

```text
ufc-fight-prediction/
├── .github/workflows/
│   └── update_ufc.yml        # Robot hebdomadaire GitHub Actions
├── data/
│   ├── raw/                  # ufc-master.csv et recent_fights.csv
│   └── processed/            # Modèle (.joblib) et historique pré-combat (.csv)
├── reports/
│   └── figures/              # Graphiques SHAP, calibration et performances (.png)
├── src/
│   ├── cleaning.py           # Nettoyage et standardisation des colonnes
│   ├── features.py           # Elo (legacy/pure/weighted_norm) et features anti-leakage
│   ├── model.py              # Entraînement XGBoost + LogReg + Modèle méthode
│   ├── predict.py            # Inférence, parsing de carte et signaux Value Bet
│   ├── update_data.py        # Scraping des résultats récents et réentraînement
│   └── benchmark_elo.py      # Duel A/B des 3 stratégies Elo
├── app.py                    # Interface web Streamlit
├── requirements.txt          # Dépendances Python
├── .gitignore
└── README.md
```

---

## 💻 Lancer le projet en local

```powershell
# 1. Cloner le dépôt
git clone [https://github.com/marousset/ufc-fight-prediction.git](https://github.com/marousset/ufc-fight-prediction.git)
cd ufc-fight-prediction

# 2. Installer les dépendances
python -m pip install -r requirements.txt

# 3. Lancer l'application Streamlit
python -m streamlit run app.py
```

### Commandes utiles

```powershell
# Synchroniser les derniers combats UFC et réentraîner le modèle
python -m src.update_data --retrain

# Réentraîner uniquement les modèles à partir des données présentes
python -m src.model

# Rejouer le benchmark comparatif des 3 variantes Elo
python -m src.benchmark_elo
```

---

## ⚠️ Avertissement

Ce projet est réalisé à des fins **d'analyse statistique et de démonstration Data Science / Machine Learning**. Les modèles prédictifs n'intègrent pas les informations extra-sportives (blessures, pesées difficiles, remplacements de dernière minute) et ne garantissent aucun gain financier.