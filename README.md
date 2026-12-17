# 🥊 UFC Fight Prediction & Value Betting Pipeline

Pipeline complet de Machine Learning pour prédire l'issue des combats UFC (**Vainqueur**, **Méthode de victoire** et **Détection de Value Bets**), alimenté par une synchronisation hebdomadaire automatique des résultats.

---

## 🏗️ Structure du projet

```text
ufc-fight-prediction/
├── maj_ufc.bat                       # Lanceur Windows (synchronisation + réentraînement UTF-8)
├── requirements.txt                  # Dépendances Python du projet
├── README.md                         # Documentation du projet
├── data/
│   ├── raw/
│   │   ├── ufc-master.csv            # Base historique principale (Kaggle)
│   │   └── recent_fights.csv         # Combats récents synchronisés automatiquement
│   └── processed/
│       ├── ufc_fighter_history.csv   # Historique pré-combat calculé sans fuite de données
│       ├── ufc_winner_model.joblib   # Modèle entraîné (Ensemble + Modèle Méthode)
│       └── last_update.log           # Journal d'exécution de la tâche planifiée Windows
└── src/
    ├── cleaning.py                   # Nettoyage, standardisation et fusion des datasets
    ├── features.py                   # Elo pondéré, forme sur 3 combats, différentiels & anti-leakage
    ├── model.py                      # Entraînement, split temporel, calibration, SHAP & backtest ROI
    ├── predict.py                    # Prédiction en ligne de commande (duel, carte --card, Value Bet)
    └── update_data.py                # Scraping incrémental des résultats UFC récents
```

---

## ⚙️ Architecture & Méthodologie

### 1. Préparation des données et anti-leakage (`src/cleaning.py`, `src/features.py`)
* **Fusion hybride :** `ufc-master.csv` est fusionné avec `recent_fights.csv` et dédoublonné sur `(date, R_fighter, B_fighter)`.
* **Propagation contrôlée (`.ffill()`) :** les statistiques techniques absentes des résultats récents (volume de frappes, takedowns, tentatives de soumission, âge) sont propagées uniquement vers l'avant par combattant afin d'éviter toute fuite d'information future.
* **Ingénierie des variables :**
  * **Score Elo dynamique pondéré** (base `1500`, bonus sur victoire avant la limite).
  * **Dynamique récente :** taux de victoire et taux de finish sur les **3 derniers combats**, série en cours (`win_streak`), jours de repos depuis le dernier combat.
  * **Différentiels physiques & techniques :** allonge, taille, âge, garde (`Orthodox`, `Southpaw`, `Switch`), précision et volume de frappes significatives, défense et volume de takedowns, tentatives de soumission.

### 2. Modélisation hiérarchique (`src/model.py`)
* **Prédiction du vainqueur :** Ensemble pondéré combinant **85 % XGBoost** et **15 % Régression Logistique**, évalué sur un split temporel strict (`Train : 6 028 combats` | `Test : 1 516 combats`).
* **Prédiction de la méthode :** Classifieur multiclasse conditionnel (`KO/TKO`, `Submission`, `Decision`) tenant compte du format (`3` ou `5` rounds) et de la catégorie de poids, croisé avec la probabilité du vainqueur pour obtenir la matrice des **6 scénarios exacts**.

---

## 📊 Performances & Backtest *Value Betting*

### Évaluation sur le jeu de test temporel (`1 516 combats`)
* **Baseline naïve (Win Streak) :** Accuracy `55,4 %`
* **Ensemble (`85 % XGBoost + 15 % LogReg`) :** Accuracy **`63,4 %`** | Log-loss **`0,6346`** | ROC-AUC **`0,694`** | Brier **`0,2221`**
* **Modèle Méthode (`KO / Sub / Décision`) :** Accuracy **`57,5 %`** | Log-loss **`0,8926`**

### Simulation *Value Betting* (mise fixe `1u` | cotes filtrées `<= 2.50`)
Le détecteur compare la probabilité de l'Ensemble à la probabilité implicite des bookmakers (après retrait de la marge) et filtre les paris à espérance positive :

| Seuil d'Edge minimal | Paris pris | Taux de réussite | Cote moyenne | Profit net | ROI | Drawdown Max |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`> +4,0 %`** | 264 | 54,5 % | 1,98 | +12,03 u | +4,56 % | 11,12 u |
| **`> +6,0 %`** | 222 | 55,0 % | 1,98 | +12,40 u | +5,59 % | 8,90 u |
| **`> +8,0 %` *(Seuil actif)*** | **180** | **56,1 %** | **2,00** | **+16,80 u** | **+9,34 %** | **9,65 u** |
| **`> +10,0 %`** | 136 | 60,3 % | 2,02 | +24,46 u | +17,99 % | 5,00 u |
| **`> +12,0 %`** | 106 | 63,2 % | 2,04 | +26,40 u | +24,91 % | 3,46 u |

---

## 🚀 Guide d'utilisation

### 1. Installation
```powershell
pip install -r requirements.txt
pip install requests beautifulsoup4
```

### 2. Entraînement complet du modèle
```powershell
python -m src.model
```

### 3. Prédictions en ligne de commande (`src/predict.py`)
* **Duel unique (avec cotes bookmakers optionnelles) :**
  ```powershell
  python -m src.predict "joshua van" "manel kape" --rounds 5 --odds 1.76 2.05
  ```
* **Carte complète (`--card`, `:5` pour 5 rounds, `@coteA/coteB` optionnel) :**
  ```powershell
  python -m src.predict --card "joshua van vs manel kape:5@1.76/2.05" "carlos prates vs michael morales:5@1.54/2.40"
  ```
* **Constructeur interactif de carte :**
  ```powershell
  python -m src.predict --card
  ```
* **Rechercher un combattant ou une catégorie :**
  ```powershell
  python -m src.predict -s "Welterweight"
  ```

### 4. Synchronisation automatique des résultats
* **Mise à jour manuelle incrémentale (réentraîne le modèle uniquement si de nouveaux combats sont ajoutés) :**
  ```powershell
  python -m src.update_data --retrain
  ```
* **Automatisation Windows (`UFC_Auto_Update`) :** la tâche planifiée exécute `maj_ufc.bat` tous les dimanches à `10:00` (avec rattrapage au démarrage si le PC était éteint). Pour vérifier le dernier journal d'exécution :
  ```powershell
  Get-Content .\data\processed\last_update.log -Encoding UTF8
  ```

---

## 🗺️ Prochaine étape
* Développement de l'interface web interactive **`app.py` (Streamlit)** pour sélectionner les combattants par catégorie, visualiser les probabilités et calculer les *Value Bets* depuis le navigateur.