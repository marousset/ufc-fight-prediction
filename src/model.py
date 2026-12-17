import argparse
import sys
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from src.cleaning import load_and_clean_data
from src.features import (
    FEATURE_COLUMNS,
    METHOD_CLASSES,
    METHOD_FEATURE_COLUMNS,
    build_method_training_dataset,
    create_differential_dataset,
)

ENSEMBLE_WEIGHT_BOOST = 0.85


def resolve_raw_csv(raw_csv: str | Path | None = None) -> Path:
    """Trouve le fichier CSV brut principal dans data/raw/ (en ignorant recent_fights.csv)."""
    if raw_csv is not None and Path(raw_csv).exists():
        return Path(raw_csv)
    raw_dir = Path("data/raw")
    candidates = [c for c in sorted(raw_dir.glob("*.csv")) if c.name != "recent_fights.csv"]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        "Aucun fichier CSV principal trouvé dans data/raw/. "
        "Télécharge un dataset UFC sur Kaggle (ex: ufc-master.csv) "
        "et place-le dans data/raw/."
    )


def odds_to_decimal(odds: pd.Series) -> np.ndarray:
    """Convertit des cotes américaines (-150/+130) ou décimales (1.67/2.30) en cotes décimales."""
    def _single_dec(o):
        if pd.isna(o) or o == 0:
            return np.nan
        if o <= -100:
            return 1.0 + (100.0 / abs(o))
        if o >= 100:
            return 1.0 + (o / 100.0)
        if o > 1.0:
            return float(o)
        return np.nan

    return odds.apply(_single_dec).to_numpy(dtype=float)


def odds_to_implied_prob(odds_a: pd.Series, odds_b: pd.Series) -> np.ndarray:
    """Convertit des cotes en probabilités normalisées (sans marge bookmaker)."""
    dec_a = odds_to_decimal(odds_a)
    dec_b = odds_to_decimal(odds_b)
    p_a = np.where(dec_a > 1.0, 1.0 / dec_a, np.nan)
    p_b = np.where(dec_b > 1.0, 1.0 / dec_b, np.nan)
    total = p_a + p_b
    return np.where(total > 0, p_a / total, np.nan)


def simulate_value_betting(
    test_df: pd.DataFrame,
    probs_model: np.ndarray,
    output_path: Path,
    thresholds: tuple[float, ...] = (0.04, 0.06, 0.08, 0.10, 0.12),
    max_odds_list: tuple[float, ...] = (2.50, 4.50),
) -> None:
    """
    Backtest financier à mise fixe (1 unité) sur le jeu de test temporel :
    compare une stratégie filtrée (cote <= 2.50) et une stratégie large (cote <= 4.50).
    """
    dec_a = odds_to_decimal(test_df["odds_A"])
    dec_b = odds_to_decimal(test_df["odds_B"])
    p_book_a = odds_to_implied_prob(test_df["odds_A"], test_df["odds_B"])
    p_book_b = 1.0 - p_book_a
    y_true = test_df["target"].to_numpy(dtype=int)

    valid = (~np.isnan(dec_a)) & (~np.isnan(dec_b)) & (~np.isnan(p_book_a))
    if valid.sum() < 20:
        return

    fig, axes = plt.subplots(1, len(max_odds_list), figsize=(13, 5))
    if len(max_odds_list) == 1:
        axes = [axes]

    for ax, max_odds in zip(axes, max_odds_list):
        print(f"\n   Simulation Value Betting (mise fixe = 1u | Cote max <= {max_odds:.2f}) :")
        print(
            f"   {'Seuil Edge':<11} | {'Paris':>5} | {'Réussite':>8} | {'Cote moy':>8} | "
            f"{'Profit':>9} | {'ROI':>8} | {'Max DD':>7}"
        )
        print("   " + "-" * 72)

        has_curves = False
        for edge_min in thresholds:
            profits = []
            wins = 0
            chosen_odds = []

            for idx in np.where(valid)[0]:
                edge_a = probs_model[idx] - p_book_a[idx]
                edge_b = (1.0 - probs_model[idx]) - p_book_b[idx]

                if edge_a >= edge_b and edge_a > edge_min and dec_a[idx] <= max_odds:
                    pnl = (dec_a[idx] - 1.0) if y_true[idx] == 1 else -1.0
                    profits.append(pnl)
                    wins += int(y_true[idx] == 1)
                    chosen_odds.append(dec_a[idx])
                elif edge_b > edge_a and edge_b > edge_min and dec_b[idx] <= max_odds:
                    pnl = (dec_b[idx] - 1.0) if y_true[idx] == 0 else -1.0
                    profits.append(pnl)
                    wins += int(y_true[idx] == 0)
                    chosen_odds.append(dec_b[idx])

            n_bets = len(profits)
            if n_bets > 0:
                total_pnl = float(np.sum(profits))
                roi = (total_pnl / n_bets) * 100.0
                win_rate = (wins / n_bets) * 100.0
                avg_odds = float(np.mean(chosen_odds))
                cum_bankroll = np.cumsum(profits)
                max_dd = float(np.max(np.maximum.accumulate(cum_bankroll) - cum_bankroll))

                print(
                    f"   > +{edge_min*100:4.1f} %   | {n_bets:>5d} | {win_rate:>7.1f}% | {avg_odds:>8.2f} | "
                    f"{total_pnl:>+8.2f}u | {roi:>+7.2f}% | {max_dd:>6.2f}u"
                )
                ax.plot(
                    range(1, n_bets + 1),
                    cum_bankroll,
                    linewidth=1.8,
                    label=f"Edge > +{edge_min*100:.0f}% ({n_bets}p | ROI {roi:+.1f}%)",
                )
                has_curves = True
            else:
                print(f"   > +{edge_min*100:4.1f} %   |     0 |        - |        - |         - |        - |       -")

        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"Bankroll — Cote max ≤ {max_odds:.2f}")
        ax.set_xlabel("Paris placés (ordre chronologique)")
        ax.set_ylabel("Profit cumulé (unités)")
        if has_curves:
            ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def generate_eda_plot(df_features: pd.DataFrame, output_path: Path) -> None:
    """Génère un visuel exploratoire sur l'impact de l'allonge et de l'âge."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    reach_df = df_features.dropna(subset=["diff_reach"]).copy()
    if len(reach_df) > 20:
        reach_df["reach_bin"] = pd.cut(reach_df["diff_reach"], bins=[-30, -10, -3, 3, 10, 30])
        reach_summary = reach_df.groupby("reach_bin", observed=False)["target"].mean().reset_index()
        sns.barplot(data=reach_summary, x="reach_bin", y="target", ax=axes[0], color="#2b5c8f")
        axes[0].axhline(0.5, color="red", linestyle="--", linewidth=1)
        axes[0].set_title("Taux de victoire selon l'écart d'allonge (cm)")
        axes[0].set_xlabel("Écart d'allonge (A - B)")
        axes[0].set_ylabel("Taux de victoire de A")
        axes[0].tick_params(axis="x", rotation=20)

    age_df = df_features.dropna(subset=["diff_age"]).copy()
    if len(age_df) > 20:
        age_df["age_bin"] = pd.cut(age_df["diff_age"], bins=[-15, -5, -2, 2, 5, 15])
        age_summary = age_df.groupby("age_bin", observed=False)["target"].mean().reset_index()
        sns.barplot(data=age_summary, x="age_bin", y="target", ax=axes[1], color="#c0392b")
        axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1)
        axes[1].set_title("Taux de victoire selon l'écart d'âge (ans)")
        axes[1].set_xlabel("Écart d'âge (A - B)")
        axes[1].set_ylabel("Taux de victoire de A")
        axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def generate_shap_plot(
    boosting_model,
    imputer: SimpleImputer,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    output_path: Path,
) -> None:
    """Calcule et sauvegarde le graphique d'importance SHAP (ou permutation importance en fallback)."""
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
    if HAS_SHAP and HAS_XGB:
        explainer = shap.TreeExplainer(boosting_model)
        shap_values = explainer.shap_values(X_test_imp)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_test_imp, show=False)
        plt.title("Impact des features différentielles sur la prédiction (SHAP)", fontsize=12, pad=12)
    else:
        perm = permutation_importance(
            boosting_model, X_test_imp, y_test, n_repeats=15, random_state=42, scoring="neg_log_loss"
        )
        importances = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()
        plt.figure(figsize=(9, 5.5))
        importances.plot(kind="barh", color="#2b5c8f")
        plt.title("Importance des variables par permutation (Gradient Boosting)", fontsize=11)
        plt.xlabel("Baisse moyenne du Log-Loss")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def generate_eval_plots(y_test: np.ndarray, preds_dict: dict[str, np.ndarray], output_path: Path) -> None:
    """Trace la courbe de calibration et la courbe ROC pour comparer les modèles."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot([0, 1], [0, 1], "k--", label="Calibration parfaite")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        for name, probs in preds_dict.items():
            valid = ~np.isnan(probs)
            prob_true, prob_pred = calibration_curve(y_test[valid], probs[valid], n_bins=8)
            axes[0].plot(prob_pred, prob_true, marker="o", label=name)
    axes[0].set_title("Courbe de calibration des probabilités")
    axes[0].set_xlabel("Probabilité prédite")
    axes[0].set_ylabel("Fréquence réelle de victoire")
    axes[0].legend()

    axes[1].plot([0, 1], [0, 1], "k--", label="Hasard (AUC = 0.50)")
    for name, probs in preds_dict.items():
        valid = ~np.isnan(probs)
        fpr, tpr, _ = roc_curve(y_test[valid], probs[valid])
        auc = roc_auc_score(y_test[valid], probs[valid])
        axes[1].plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")
    axes[1].set_title("Courbe ROC sur les événements récents (Test)")
    axes[1].set_xlabel("Taux de faux positifs")
    axes[1].set_ylabel("Taux de vrais positifs")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_training_pipeline(
    raw_csv: str | Path | None = "data/raw/ufc_fights.csv",
    processed_dir: str | Path = "data/processed",
    figures_dir: str | Path = "reports/figures",
) -> None:
    csv_path = resolve_raw_csv(raw_csv)
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(figures_dir).mkdir(parents=True, exist_ok=True)

    print(f"1/5 - Chargement et nettoyage de {csv_path}...")
    df_clean = load_and_clean_data(csv_path)

    print("2/5 - Calcul des historiques pré-combat (Elo pondéré + anti-leakage)...")
    df_features, long_history = create_differential_dataset(df_clean)
    df_features.to_csv(Path(processed_dir) / "ufc_differential_dataset.csv", index=False)
    long_history.to_csv(Path(processed_dir) / "ufc_fighter_history.csv", index=False)

    generate_eda_plot(df_features, Path(figures_dir) / "eda_key_insights.png")

    cutoff_date = df_features["date"].quantile(0.80)
    train_df = df_features[df_features["date"] < cutoff_date].copy()
    test_df = df_features[df_features["date"] >= cutoff_date].copy()

    active_features = [c for c in FEATURE_COLUMNS if train_df[c].notna().any()]

    X_train, y_train = train_df[active_features], train_df["target"].to_numpy()
    X_test, y_test = test_df[active_features], test_df["target"].to_numpy()

    print(f"3/5 - Split temporel au {cutoff_date.date()} | Train: {len(train_df)} combats | Test: {len(test_df)} combats")

    logreg_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    logreg_pipe.fit(X_train, y_train)
    probs_lr = logreg_pipe.predict_proba(X_test)[:, 1]

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)

    if HAS_XGB:
        boost_name = "XGBoost"
        boost_clf = xgb.XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=42,
        )
    else:
        boost_name = "HistGradientBoosting"
        boost_clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=3,
            learning_rate=0.03,
            l2_regularization=2.0,
            random_state=42,
        )

    boost_clf.fit(X_train_imp, y_train)
    probs_boost = boost_clf.predict_proba(X_test_imp)[:, 1]

    # Ensemble hybride (85% XGBoost + 15% Régression Logistique)
    w_boost = ENSEMBLE_WEIGHT_BOOST
    probs_ensemble = w_boost * probs_boost + (1.0 - w_boost) * probs_lr

    # --- Modèle secondaire : méthode de victoire (KO/TKO, Submission, Decision) ---
    X_method, y_method = build_method_training_dataset(df_features)
    method_dates = df_features.loc[X_method.index, "date"]
    m_train_mask = method_dates < cutoff_date
    m_test_mask = ~m_train_mask

    active_method_features = [c for c in METHOD_FEATURE_COLUMNS if X_method.loc[m_train_mask, c].notna().any()]
    method_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_m_train = method_imputer.fit_transform(X_method.loc[m_train_mask, active_method_features])
    X_m_test = method_imputer.transform(X_method.loc[m_test_mask, active_method_features])
    y_m_train = y_method.loc[m_train_mask].to_numpy()
    y_m_test = y_method.loc[m_test_mask].to_numpy()

    if HAS_XGB:
        method_clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=len(METHOD_CLASSES),
            eval_metric="mlogloss",
            n_estimators=250,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=2.0,
            random_state=42,
        )
    else:
        method_clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=3,
            learning_rate=0.03,
            l2_regularization=2.0,
            random_state=42,
        )

    method_clf.fit(X_m_train, y_m_train)
    probs_method = method_clf.predict_proba(X_m_test)

    naive_pred = (X_test["diff_win_streak"].fillna(0) >= 0).astype(int).to_numpy()

    print("\n4/5 - Évaluation sur le jeu de test temporel :")
    print(f"  • Baseline Naïve (Win Streak)  -> Accuracy: {accuracy_score(y_test, naive_pred):.3f}")
    print(
        f"  • Régression Logistique        -> Accuracy: {accuracy_score(y_test, probs_lr >= 0.5):.3f} | "
        f"Log-loss: {log_loss(y_test, probs_lr):.4f} | ROC-AUC: {roc_auc_score(y_test, probs_lr):.3f} | "
        f"Brier: {brier_score_loss(y_test, probs_lr):.4f}"
    )
    print(
        f"  • {boost_name:<28} -> Accuracy: {accuracy_score(y_test, probs_boost >= 0.5):.3f} | "
        f"Log-loss: {log_loss(y_test, probs_boost):.4f} | ROC-AUC: {roc_auc_score(y_test, probs_boost):.3f} | "
        f"Brier: {brier_score_loss(y_test, probs_boost):.4f}"
    )
    print(
        f"  • Ensemble (85% XGB + 15% LR)  -> Accuracy: {accuracy_score(y_test, probs_ensemble >= 0.5):.3f} | "
        f"Log-loss: {log_loss(y_test, probs_ensemble):.4f} | ROC-AUC: {roc_auc_score(y_test, probs_ensemble):.3f} | "
        f"Brier: {brier_score_loss(y_test, probs_ensemble):.4f}"
    )
    print(
        f"  • Méthode (KO / Sub / Décision)-> Accuracy: {accuracy_score(y_m_test, probs_method.argmax(axis=1)):.3f} | "
        f"Log-loss: {log_loss(y_m_test, probs_method):.4f}"
    )

    preds_to_plot = {
        "Régression Logistique": probs_lr,
        boost_name: probs_boost,
        "Ensemble (XGB + LR)": probs_ensemble,
    }

    if "odds_A" in test_df.columns and "odds_B" in test_df.columns:
        probs_odds = odds_to_implied_prob(test_df["odds_A"], test_df["odds_B"])
        valid_odds = ~np.isnan(probs_odds)
        if valid_odds.sum() > 20:
            preds_to_plot["Bookmakers (Cotes)"] = probs_odds
            print(
                f"  • Bookmakers (Cotes implicites)-> Accuracy: {accuracy_score(y_test[valid_odds], probs_odds[valid_odds] >= 0.5):.3f} | "
                f"Log-loss: {log_loss(y_test[valid_odds], probs_odds[valid_odds]):.4f} | "
                f"ROC-AUC: {roc_auc_score(y_test[valid_odds], probs_odds[valid_odds]):.3f}"
            )
            simulate_value_betting(test_df, probs_ensemble, Path(figures_dir) / "value_betting_roi.png")

    print("\n5/5 - Génération des graphiques SHAP, calibration et sauvegarde du modèle...")
    generate_shap_plot(boost_clf, imputer, X_test, y_test, Path(figures_dir) / "shap_summary.png")
    generate_eval_plots(y_test, preds_to_plot, Path(figures_dir) / "calibration_and_roc.png")

    artifact = {
        "imputer": imputer,
        "model": boost_clf,
        "model_name": boost_name,
        "logreg": logreg_pipe,
        "ensemble_weight": w_boost,
        "features": active_features,
        "method_imputer": method_imputer,
        "method_model": method_clf,
        "method_features": active_method_features,
        "method_classes": METHOD_CLASSES,
    }
    joblib.dump(artifact, Path(processed_dir) / "ufc_winner_model.joblib")
    print("Terminé ! Modèle sauvegardé dans data/processed/ufc_winner_model.joblib")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîner le modèle de prédiction UFC (Projet U3).")
    parser.add_argument("--data", default="data/raw/ufc_fights.csv", help="Chemin vers le CSV brut UFC")
    args = parser.parse_args()
    run_training_pipeline(raw_csv=args.data)