import joblib
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.cleaning import load_and_clean_data
from src.features import create_differential_dataset
from src.model import resolve_raw_csv


def run_elo_benchmark():
    df_clean = load_and_clean_data(resolve_raw_csv())
    artifact = joblib.load("data/processed/ufc_winner_model.joblib")
    features = artifact["features"]

    modes = {
        "1. Elo Actuel (legacy)": "legacy",
        "2. Elo Pur (sans bonus finish)": "pure",
        "3. Elo Pondéré (Round + Catégorie)": "weighted_norm",
    }

    print("\n📊 COMPARATIF ELO SUR LE TEST TEMPOREL\n" + "-" * 76)
    for label, mode in modes.items():
        diff_df, _ = create_differential_dataset(df_clean, random_state=42, elo_mode=mode)
        diff_df = diff_df.sort_values(["date", "fight_id"]).reset_index(drop=True)

        X = diff_df[features]
        y = diff_df["target"].astype(int)
        split_idx = int(len(diff_df) * 0.80)

        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        imp = SimpleImputer(strategy="median")
        X_tr_imp = imp.fit_transform(X_train)
        X_te_imp = imp.transform(X_test)

        xgb = XGBClassifier(
            n_estimators=220, max_depth=3, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss"
        )
        xgb.fit(X_tr_imp, y_train)

        lr = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=1000),
        )
        lr.fit(X_train, y_train)

        probs = 0.85 * xgb.predict_proba(X_te_imp)[:, 1] + 0.15 * lr.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        print(
            f"{label:<36} | Acc: {accuracy_score(y_test, preds):.3f} | "
            f"LogLoss: {log_loss(y_test, probs):.4f} | "
            f"AUC: {roc_auc_score(y_test, probs):.3f} | "
            f"Brier: {brier_score_loss(y_test, probs):.4f}"
        )


if __name__ == "__main__":
    run_elo_benchmark()