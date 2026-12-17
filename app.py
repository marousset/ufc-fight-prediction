import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import (
    METHOD_CLASSES,
    build_method_features_row,
    compute_opposite_stance,
    encode_southpaw_score,
)
from src.predict import (
    _load_history_with_divisions,
    evaluate_value_signal,
    get_latest_fighter_profile,
    parse_card_entry,
)
from src.update_data import sync_recent_fights

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
MODEL_PATH = PROCESSED_DIR / "ufc_winner_model.joblib"
ROOKIE_LABEL = "🆕 Débutant UFC (hors base)"

st.set_page_config(
    page_title="UFC Fight Predictor & Value Bets",
    page_icon="🥊",
    layout="wide",
)


@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_fighter_history():
    return _load_history_with_divisions(PROCESSED_DIR)


def build_rookie_profile(name: str = "Débutant UFC") -> pd.Series:
    """Profil neutre pour un combattant faisant ses débuts à l'UFC."""
    return pd.Series({
        "fighter": name,
        "pre_elo": 1500.0,
        "reach_cms": np.nan,
        "height_cms": np.nan,
        "age": np.nan,
        "pre_win_rate": 0.50,
        "pre_recent_win_rate_3": 0.50,
        "pre_recent_finish_rate_3": 0.50,
        "pre_win_streak": 0,
        "pre_fights": 0,
        "pre_str_acc": np.nan,
        "pre_str_def": np.nan,
        "pre_sig_str_landed": np.nan,
        "pre_td_acc": np.nan,
        "pre_td_def": np.nan,
        "pre_td_landed": np.nan,
        "pre_sub_att": np.nan,
        "pre_ko_win_rate": np.nan,
        "pre_sub_win_rate": np.nan,
        "pre_dec_win_rate": np.nan,
        "pre_ko_loss_rate": np.nan,
        "pre_sub_loss_rate": np.nan,
        "pre_dec_loss_rate": np.nan,
        "days_since_last_fight": np.nan,
        "stance": np.nan,
        "weight_class": "Inconnue",
    })


def resolve_profile(history_df: pd.DataFrame, fighter_name: str) -> tuple[pd.Series, bool]:
    """Retourne (profil, is_rookie) pour un combattant connu ou un nouveau venu."""
    if fighter_name == ROOKIE_LABEL:
        return build_rookie_profile("Débutant UFC"), True
    try:
        prof = get_latest_fighter_profile(history_df, fighter_name)
        is_rookie = int(prof.get("pre_fights", 0)) == 0
        return prof, is_rookie
    except ValueError:
        return build_rookie_profile(fighter_name), True


def compute_fractional_kelly(
    prob: float,
    odds: float,
    bankroll: float,
    fraction: float = 0.25,
    max_stake_pct: float = 0.05,
) -> dict:
    """Calcule la mise recommandée selon le critère de Kelly fractionné plafonné."""
    if odds <= 1.0 or bankroll <= 0.0:
        return {"full_kelly_pct": 0.0, "adj_pct": 0.0, "stake": 0.0, "ev_pct": 0.0}
    b = odds - 1.0
    q = 1.0 - prob
    full_k = max(0.0, (prob * b - q) / b)
    adj_k = min(full_k * fraction, max_stake_pct)
    ev = (prob * odds) - 1.0
    return {
        "full_kelly_pct": full_k * 100.0,
        "adj_pct": adj_k * 100.0,
        "stake": round(bankroll * adj_k, 2),
        "ev_pct": ev * 100.0,
    }


def run_single_prediction(
    fighter_a: str,
    fighter_b: str,
    rounds: int,
    artifact: dict,
    history_df: pd.DataFrame,
) -> dict:
    prof_a, rookie_a = resolve_profile(history_df, fighter_a)
    prof_b, rookie_b = resolve_profile(history_df, fighter_b)

    sp_a = encode_southpaw_score(prof_a.get("stance"))
    sp_b = encode_southpaw_score(prof_b.get("stance"))
    diff_sp = (sp_a - sp_b) if (pd.notna(sp_a) and pd.notna(sp_b)) else np.nan
    opp_stance = compute_opposite_stance(prof_a.get("stance"), prof_b.get("stance"))

    all_diffs = pd.DataFrame([{
        "diff_elo": prof_a["pre_elo"] - prof_b["pre_elo"],
        "diff_reach": prof_a["reach_cms"] - prof_b["reach_cms"],
        "diff_height": prof_a["height_cms"] - prof_b["height_cms"],
        "diff_age": prof_a["age"] - prof_b["age"],
        "diff_win_rate": prof_a["pre_win_rate"] - prof_b["pre_win_rate"],
        "diff_recent_win_rate_3": prof_a["pre_recent_win_rate_3"] - prof_b["pre_recent_win_rate_3"],
        "diff_recent_finish_rate_3": prof_a["pre_recent_finish_rate_3"] - prof_b["pre_recent_finish_rate_3"],
        "diff_win_streak": prof_a["pre_win_streak"] - prof_b["pre_win_streak"],
        "diff_experience": prof_a["pre_fights"] - prof_b["pre_fights"],
        "diff_str_acc": prof_a["pre_str_acc"] - prof_b["pre_str_acc"],
        "diff_str_def": prof_a["pre_str_def"] - prof_b["pre_str_def"],
        "diff_str_landed": prof_a["pre_sig_str_landed"] - prof_b["pre_sig_str_landed"],
        "diff_td_acc": prof_a["pre_td_acc"] - prof_b["pre_td_acc"],
        "diff_td_def": prof_a["pre_td_def"] - prof_b["pre_td_def"],
        "diff_td_landed": prof_a["pre_td_landed"] - prof_b["pre_td_landed"],
        "diff_sub_att": prof_a["pre_sub_att"] - prof_b["pre_sub_att"],
        "diff_days_rest": prof_a["days_since_last_fight"] - prof_b["days_since_last_fight"],
        "diff_stance_southpaw": diff_sp,
        "is_opposite_stance": opp_stance,
    }])

    row = all_diffs[artifact["features"]]
    X_imp = artifact["imputer"].transform(row)
    prob_a_xgb = float(artifact["model"].predict_proba(X_imp)[0, 1])
    prob_a_lr = float(artifact["logreg"].predict_proba(row)[0, 1])
    w_xgb = float(artifact.get("ensemble_weight", 0.85))
    prob_a_ens = w_xgb * prob_a_xgb + (1.0 - w_xgb) * prob_a_lr
    prob_b_ens = 1.0 - prob_a_ens

    div_a = prof_a.get("weight_class") if pd.notna(prof_a.get("weight_class")) else "Inconnue"
    div_b = prof_b.get("weight_class") if pd.notna(prof_b.get("weight_class")) else "Inconnue"
    bout_div = div_a if div_a != "Inconnue" else div_b

    joint_a, joint_b, m_classes = None, None, []
    if "method_model" in artifact and "method_imputer" in artifact:
        m_features = artifact["method_features"]
        m_classes = artifact.get("method_classes", METHOD_CLASSES)

        X_m_a = pd.DataFrame([build_method_features_row(prof_a, prof_b, bout_div, rounds)])[m_features]
        X_m_b = pd.DataFrame([build_method_features_row(prof_b, prof_a, bout_div, rounds)])[m_features]

        p_cond_a = artifact["method_model"].predict_proba(artifact["method_imputer"].transform(X_m_a))[0]
        p_cond_b = artifact["method_model"].predict_proba(artifact["method_imputer"].transform(X_m_b))[0]

        joint_a = prob_a_ens * p_cond_a
        joint_b = prob_b_ens * p_cond_b

    return {
        "prof_a": prof_a,
        "prof_b": prof_b,
        "rookie_a": rookie_a,
        "rookie_b": rookie_b,
        "div_a": div_a,
        "div_b": div_b,
        "prob_a_ens": prob_a_ens,
        "prob_b_ens": prob_b_ens,
        "prob_a_xgb": prob_a_xgb,
        "prob_a_lr": prob_a_lr,
        "joint_a": joint_a,
        "joint_b": joint_b,
        "m_classes": m_classes,
    }


def fmt_val(val, suffix="", decimals=1, is_pct=False):
    if pd.isna(val):
        return "N/A"
    if is_pct:
        return f"{val * 100:.{decimals}f}%"
    return f"{val:.{decimals}f}{suffix}"


# --- CHARGEMENT INITIAL ---
artifact = load_model_artifact()
if artifact is None:
    st.error("Modèle introuvable (`data/processed/ufc_winner_model.joblib`). Lance d'abord `python -m src.model`.")
    st.stop()

history_df = load_fighter_history()
latest_roster = (
    history_df.dropna(subset=["fighter"])
    .sort_values(["date", "fight_id"])
    .drop_duplicates("fighter", keep="last")
)
last_db_date = pd.to_datetime(history_df["date"], errors="coerce").max()

# --- BARRE LATÉRALE : BASE, VALUE BET & GESTION DE BANKROLL ---
with st.sidebar:
    st.header("⚙️ Base & Paramètres")
    col_sb1, col_sb2 = st.columns(2)
    col_sb1.metric("Combattants", f"{len(latest_roster):,}".replace(",", " "))
    col_sb2.metric("Dernier UFC", last_db_date.strftime("%d/%m/%y") if pd.notna(last_db_date) else "N/A")

    st.divider()
    st.subheader("🎯 Filtres Value Bet")
    min_edge_pct = st.slider("Edge minimal (%)", min_value=2.0, max_value=15.0, value=8.0, step=0.5)
    max_odds_val = st.slider("Cote décimale max", min_value=1.50, max_value=4.50, value=2.50, step=0.10)

    st.divider()
    st.subheader("💼 Gestion de Bankroll (Kelly)")
    bankroll_eur = st.number_input("Capital de départ (€)", min_value=10.0, max_value=100000.0, value=500.0, step=50.0)
    kelly_fraction = st.select_slider(
        "Fraction de Kelly",
        options=[0.10, 0.25, 0.50, 1.00],
        value=0.25,
        format_func=lambda x: f"{int(x*100)}% Kelly" + (" (Recommandé)" if x == 0.25 else ""),
    )
    max_stake_pct = st.slider("Plafond max par pari (%)", min_value=1.0, max_value=10.0, value=5.0, step=0.5)

    st.divider()
    if st.button("🔄 Synchroniser les résultats UFC", use_container_width=True):
        with st.spinner("Recherche des nouveaux événements UFC..."):
            added = sync_recent_fights(retrain=True)
        st.cache_data.clear()
        st.cache_resource.clear()
        if added > 0:
            st.success(f"{added} nouveau(x) combat(s) ajouté(s) et modèle réentraîné !")
            st.rerun()
        else:
            st.info("Base déjà à jour.")

# --- EN-TÊTE ---
st.title("🥊 UFC Fight Predictor & Value Betting")
st.caption("Modèle hybride Ensemble (85 % XGBoost + 15 % Régression Logistique) • Kelly fractionné • Explicabilité temps réel.")

tab_duel, tab_card, tab_perf = st.tabs([
    "⚔️ Duel & Value Bet",
    "📋 Soirée Complète (Carte UFC)",
    "📈 Performance & Coulisses",
])

# ==============================================================================
# ONGLET 1 : DUEL UNIQUE
# ==============================================================================
with tab_duel:
    divisions = ["Toutes les catégories"] + sorted(
        latest_roster["weight_class"].dropna().astype(str).unique().tolist()
    )
    selected_div = st.selectbox("Filtrer par catégorie de poids", divisions, index=0)

    if selected_div == "Toutes les catégories":
        pool = latest_roster.sort_values("fighter")
    else:
        pool = latest_roster[latest_roster["weight_class"] == selected_div].sort_values("fighter")

    fighter_names = [ROOKIE_LABEL] + pool["fighter"].tolist()
    default_a = fighter_names.index("Joshua Van") if "Joshua Van" in fighter_names else 1
    default_b = fighter_names.index("Manel Kape") if "Manel Kape" in fighter_names else min(2, len(fighter_names) - 1)

    col_sel1, col_sel2, col_sel3 = st.columns([2, 2, 1])
    with col_sel1:
        fighter_a = st.selectbox("🔴 Combattant A", fighter_names, index=default_a)
    with col_sel2:
        fighter_b = st.selectbox("🔵 Combattant B", fighter_names, index=default_b)
    with col_sel3:
        rounds = st.radio("Format", [3, 5], index=1, horizontal=True, format_func=lambda r: f"{r} Rds")

    if fighter_a == fighter_b and fighter_a != ROOKIE_LABEL:
        st.warning("Sélectionne deux combattants différents pour lancer la simulation.")
    else:
        pred = run_single_prediction(fighter_a, fighter_b, rounds, artifact, history_df)
        pa, pb = pred["prob_a_ens"], pred["prob_b_ens"]
        prof_a, prof_b = pred["prof_a"], pred["prof_b"]
        has_rookie = pred["rookie_a"] or pred["rookie_b"]

        if has_rookie:
            who = []
            if pred["rookie_a"]:
                who.append(fighter_a)
            if pred["rookie_b"]:
                who.append(fighter_b)
            st.warning(
                f"⚠️ **Nouveau venu UFC détecté ({', '.join(who)}) :** historique UFC vide — "
                "statistiques imputées par défaut et signal Value Bet désactivé par sécurité."
            )

        if (
            not has_rookie
            and pred["div_a"] != pred["div_b"]
            and "Inconnue" not in (pred["div_a"], pred["div_b"])
        ):
            st.warning(
                f"🔄 **Changement de division détecté ({pred['div_a']} vs {pred['div_b']}) :** "
                "les statistiques passées proviennent de catégories différentes."
            )

        st.divider()
        m1, m2, m3 = st.columns([2, 1, 2])
        with m1:
            st.subheader(f"🔴 {fighter_a}")
            st.metric("Probabilité Ensemble", f"{pa:.1%}", delta=f"{(pa - pb)*100:+.1f} pts vs adv.")
            st.caption(f"XGBoost : {pred['prob_a_xgb']:.1%} | LogReg : {pred['prob_a_lr']:.1%}")
        with m2:
            st.markdown("<h3 style='text-align:center; padding-top:24px;'>VS</h3>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align:center; color:gray;'>{rounds} rounds</p>", unsafe_allow_html=True)
        with m3:
            st.subheader(f"🔵 {fighter_b}")
            st.metric("Probabilité Ensemble", f"{pb:.1%}", delta=f"{(pb - pa)*100:+.1f} pts vs adv.")
            st.caption(f"XGBoost : {1 - pred['prob_a_xgb']:.1%} | LogReg : {1 - pred['prob_a_lr']:.1%}")

        st.progress(float(pa))

        st.subheader("💰 Calculateur de Value Bet & Mise Kelly")
        oc1, oc2, oc3 = st.columns([1, 1, 2])
        with oc1:
            odds_a = st.number_input(f"Cote décimale {fighter_a}", min_value=1.01, max_value=25.0, value=1.76, step=0.05)
        with oc2:
            odds_b = st.number_input(f"Cote décimale {fighter_b}", min_value=1.01, max_value=25.0, value=2.05, step=0.05)
        with oc3:
            inv_a, inv_b = 1.0 / odds_a, 1.0 / odds_b
            vig = (inv_a + inv_b) - 1.0
            p_book_a = inv_a / (inv_a + inv_b)
            p_book_b = 1.0 - p_book_a
            edge_a = pa - p_book_a
            edge_b = pb - p_book_b

            if has_rookie:
                st.info("🚫 Signal Value Bet désactivé : un combattant débutant n'a pas d'historique UFC fiable.")
            else:
                signal = evaluate_value_signal(
                    fighter_a,
                    fighter_b,
                    pa,
                    pb,
                    odds_a,
                    odds_b,
                    min_edge=min_edge_pct / 100.0,
                    max_odds=max_odds_val,
                )
                if signal and signal.startswith("🔥"):
                    st.success(signal)
                    target_prob, target_odds, target_name = (
                        (pa, odds_a, fighter_a) if edge_a >= edge_b else (pb, odds_b, fighter_b)
                    )
                    kelly_res = compute_fractional_kelly(
                        target_prob,
                        target_odds,
                        bankroll_eur,
                        fraction=kelly_fraction,
                        max_stake_pct=max_stake_pct / 100.0,
                    )
                    st.markdown(
                        f"💵 **Mise conseillée ({int(kelly_fraction*100)}% Kelly, plafond {max_stake_pct:.0f}%) :** "
                        f"**{kelly_res['stake']:.2f} €** ({kelly_res['adj_pct']:.2f}% de {bankroll_eur:.0f} €) "
                        f"sur **{target_name}** • Espérance mathématique (EV) : **{kelly_res['ev_pct']:+.1f}%**"
                    )
                elif signal and signal.startswith("⚠️"):
                    st.warning(signal)
                else:
                    st.info(signal or "Renseigne des cotes valides.")

            st.caption(
                f"Proba bookmaker sans marge ({vig*100:.1f}% vig) : "
                f"**{fighter_a} {p_book_a:.1%}** (Edge {edge_a*100:+.1f}%) | "
                f"**{fighter_b} {p_book_b:.1%}** (Edge {edge_b*100:+.1f}%)"
            )

        with st.container(border=True):
            st.subheader("🧠 Pourquoi ce résultat ?")
            reasons = []
            elo_diff = prof_a["pre_elo"] - prof_b["pre_elo"]
            if abs(elo_diff) >= 15:
                leader = fighter_a if elo_diff > 0 else fighter_b
                reasons.append(f"**Niveau Elo :** avantage de **{abs(elo_diff):.0f} pts** pour {leader}")

            str_diff = prof_a["pre_sig_str_landed"] - prof_b["pre_sig_str_landed"]
            if pd.notna(str_diff) and abs(str_diff) >= 0.5:
                leader = fighter_a if str_diff > 0 else fighter_b
                reasons.append(f"**Volume de frappes :** **+{abs(str_diff):.2f} frappes/min** en faveur de {leader}")

            form_diff = prof_a["pre_recent_win_rate_3"] - prof_b["pre_recent_win_rate_3"]
            if pd.notna(form_diff) and abs(form_diff) >= 0.25:
                leader = fighter_a if form_diff > 0 else fighter_b
                reasons.append(f"**Forme récente (3 combats) :** meilleure dynamique pour {leader}")

            reach_diff = prof_a["reach_cms"] - prof_b["reach_cms"]
            if pd.notna(reach_diff) and abs(reach_diff) >= 5:
                leader = fighter_a if reach_diff > 0 else fighter_b
                reasons.append(f"**Allonge :** **+{abs(reach_diff):.0f} cm** pour {leader}")

            if reasons:
                st.markdown(" • ".join(reasons))
            else:
                st.markdown("Profils statistiques très équilibrés : le modèle s'appuie sur de fins écarts défensifs et de style.")

            with st.expander("ℹ️ Comment fonctionne le calcul et pourquoi diffère-t-il parfois des bookmakers ?"):
                st.markdown(
                    """
                    **1. Construction de la probabilité :**
                    * Le modèle combine **85 % XGBoost** (interactions de styles) et **15 % Régression Logistique** (écarts linéaires comme l'Elo).
                    * Les méthodes (**KO/TKO, Soumission, Décision**) sont estimées séparément selon le format (`3` ou `5` rounds) et croisées avec la probabilité du vainqueur.

                    **2. Pourquoi un écart avec les cotes bookmakers ?**
                    * **Effet de popularité (*Hype*) :** les bookmakers baissent la cote des combattants très médiatisés pour équilibrer les mises du public.
                    * **Contexte extra-sportif :** les blessures, remplacements de dernière minute (*short notice*) ou pesées difficiles sont intégrés par le marché mais absents des statistiques historiques.
                    * **Marge des opérateurs :** les cotes incluent une commission (~5 %) retirée automatiquement avant le calcul de l'*Edge*.
                    """
                )

        col_meth, col_prof = st.columns(2)
        with col_meth:
            st.subheader("🎯 Scénarios Vainqueur × Méthode")
            if pred["joint_a"] is not None:
                labels_fr = {"KO/TKO": "KO / TKO", "Submission": "Soumission", "Decision": "Décision"}
                rows_m = []
                for idx, cls_name in enumerate(pred["m_classes"]):
                    lib = labels_fr.get(cls_name, cls_name)
                    rows_m.append({
                        "Méthode": lib,
                        fighter_a: round(float(pred["joint_a"][idx]) * 100, 1),
                        fighter_b: round(float(pred["joint_b"][idx]) * 100, 1),
                    })
                df_m = pd.DataFrame(rows_m)
                st.bar_chart(df_m.set_index("Méthode"))
                st.dataframe(
                    df_m.style.format({fighter_a: "{:.1f}%", fighter_b: "{:.1f}%"}),
                    use_container_width=True,
                    hide_index=True,
                )

        with col_prof:
            st.subheader("📊 Comparatif des Profils Pré-Combat")
            streak_a = f"{int(prof_a['pre_win_streak']):+d}" if pd.notna(prof_a["pre_win_streak"]) else "N/A"
            streak_b = f"{int(prof_b['pre_win_streak']):+d}" if pd.notna(prof_b["pre_win_streak"]) else "N/A"
            comp_data = [
                ("Catégorie", pred["div_a"], pred["div_b"]),
                ("Score Elo", fmt_val(prof_a["pre_elo"], decimals=0), fmt_val(prof_b["pre_elo"], decimals=0)),
                ("Combats UFC", fmt_val(prof_a["pre_fights"], decimals=0), fmt_val(prof_b["pre_fights"], decimals=0)),
                ("Taux victoire UFC", fmt_val(prof_a["pre_win_rate"], is_pct=True), fmt_val(prof_b["pre_win_rate"], is_pct=True)),
                ("Forme (3 derniers)", fmt_val(prof_a["pre_recent_win_rate_3"], is_pct=True), fmt_val(prof_b["pre_recent_win_rate_3"], is_pct=True)),
                ("Série en cours", streak_a, streak_b),
                ("Garde", str(prof_a.get("stance") or "N/A"), str(prof_b.get("stance") or "N/A")),
                ("Allonge", fmt_val(prof_a["reach_cms"], " cm", 0), fmt_val(prof_b["reach_cms"], " cm", 0)),
                ("Âge", fmt_val(prof_a["age"], " ans", 0), fmt_val(prof_b["age"], " ans", 0)),
                ("Frappes / min", fmt_val(prof_a["pre_sig_str_landed"], decimals=2), fmt_val(prof_b["pre_sig_str_landed"], decimals=2)),
                ("Défense frappes", fmt_val(prof_a["pre_str_def"], is_pct=True), fmt_val(prof_b["pre_str_def"], is_pct=True)),
                ("Takedowns / 15m", fmt_val(prof_a["pre_td_landed"], decimals=2), fmt_val(prof_b["pre_td_landed"], decimals=2)),
                ("Défense TD", fmt_val(prof_a["pre_td_def"], is_pct=True), fmt_val(prof_b["pre_td_def"], is_pct=True)),
            ]
            df_comp = pd.DataFrame(comp_data, columns=["Indicateur", fighter_a, fighter_b])
            st.dataframe(df_comp, use_container_width=True, hide_index=True)

# ==============================================================================
# ONGLET 2 : CARTE COMPLÈTE TRIÉE PAR EDGE DÉCROISSANT
# ==============================================================================
with tab_card:
    st.subheader("📋 Simuler une soirée UFC complète (triée par Edge décroissant)")
    st.markdown(
        "Saisis un combat par ligne au format `Combattant A vs Combattant B[:5][@coteA/coteB]` "
        "(`:5` et les cotes `@coteA/coteB` sont optionnels)."
    )

    sample_card = (
        "Joshua Van vs Manel Kape:5@1.76/2.05\n"
        "Carlos Prates vs Michael Morales:5@1.54/2.40\n"
        "Charles Oliveira vs Michael Chandler:3"
    )
    card_text = st.text_area("Affiches de la carte", value=sample_card, height=140)

    if st.button("🚀 Analyser toute la carte", type="primary"):
        lines = [ln.strip() for ln in card_text.splitlines() if ln.strip()]
        results = []
        labels_fr = {"KO/TKO": "KO / TKO", "Submission": "Soumission", "Decision": "Décision"}

        for line in lines:
            try:
                parsed = parse_card_entry(line)
                pred = run_single_prediction(
                    parsed["fighter_a"],
                    parsed["fighter_b"],
                    parsed["rounds"],
                    artifact,
                    history_df,
                )
                pa, pb = pred["prob_a_ens"], pred["prob_b_ens"]
                fa_real, fb_real = pred["prof_a"]["fighter"], pred["prof_b"]["fighter"]
                fav = fa_real if pa >= pb else fb_real
                fav_p = max(pa, pb)

                top_scen = "N/A"
                if pred["joint_a"] is not None:
                    scenarios = []
                    for idx, cls_name in enumerate(pred["m_classes"]):
                        lib = labels_fr.get(cls_name, cls_name)
                        scenarios.append((pred["joint_a"][idx], f"{fa_real.split()[-1]} par {lib} ({pred['joint_a'][idx]:.1%})"))
                        scenarios.append((pred["joint_b"][idx], f"{fb_real.split()[-1]} par {lib} ({pred['joint_b'][idx]:.1%})"))
                    top_scen = max(scenarios, key=lambda x: x[0])[1]

                best_edge = -999.0
                kelly_str = "—"
                sig = "—"

                if pred["rookie_a"] or pred["rookie_b"]:
                    sig = "🚫 Débutant UFC (ignoré)"
                elif parsed["dec_a"] and parsed["dec_b"]:
                    inv_a, inv_b = 1.0 / parsed["dec_a"], 1.0 / parsed["dec_b"]
                    p_bk_a = inv_a / (inv_a + inv_b)
                    p_bk_b = 1.0 - p_bk_a
                    e_a, e_b = pa - p_bk_a, pb - p_bk_b
                    best_edge = max(e_a, e_b)

                    sig = evaluate_value_signal(
                        fa_real,
                        fb_real,
                        pa,
                        pb,
                        parsed["dec_a"],
                        parsed["dec_b"],
                        min_edge=min_edge_pct / 100.0,
                        max_odds=max_odds_val,
                    ) or "—"

                    if sig.startswith("🔥"):
                        t_prob, t_odds = (pa, parsed["dec_a"]) if e_a >= e_b else (pb, parsed["dec_b"])
                        k_info = compute_fractional_kelly(
                            t_prob, t_odds, bankroll_eur, kelly_fraction, max_stake_pct / 100.0
                        )
                        kelly_str = f"{k_info['stake']:.2f} € ({k_info['adj_pct']:.1f}%)"

                results.append({
                    "_sort_edge": best_edge,
                    "Combat": f"{fa_real} vs {fb_real}",
                    "Rds": parsed["rounds"],
                    "Favori (Ensemble)": f"{fav} ({fav_p:.1%})",
                    "Scénario #1": top_scen,
                    "Edge Max": f"{best_edge*100:+.1f}%" if best_edge > -900 else "—",
                    "Signal Cotes": sig,
                    "Mise Kelly": kelly_str,
                })
            except Exception as err:
                st.warning(f"Ligne ignorée (`{line}`) : {err}")

        if results:
            df_card = (
                pd.DataFrame(results)
                .sort_values("_sort_edge", ascending=False)
                .drop(columns=["_sort_edge"])
            )
            st.dataframe(df_card, use_container_width=True, hide_index=True)

# ==============================================================================
# ONGLET 3 : PERFORMANCE & COULISSES (SHAP, CALIBRATION, ROI)
# ==============================================================================
with tab_perf:
    st.subheader("📈 Validation Temporelle & Backtest Value Betting")
    st.markdown(
        "Évaluation stricte hors-échantillon sur les **1 516 combats les plus récents** "
        "(entraîné sur les 6 028 combats antérieurs sans fuite temporelle)."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy Ensemble", "63.4%", delta="+8.0 pts vs Baseline")
    k2.metric("Log-loss", "0.6346")
    k3.metric("ROC-AUC", "0.694")
    k4.metric("Accuracy Méthode", "57.5%")

    st.divider()
    st.subheader("💹 Backtest Stratégie Value Betting (Mise fixe 1u | Cote max <= 2.50)")
    roi_data = pd.DataFrame([
        {"Seuil Edge": "> +4.0 %", "Paris pris": 264, "Réussite": "54.5 %", "Cote moyenne": 1.98, "Profit net": "+12.03 u", "ROI": "+4.56 %", "Drawdown Max": "11.12 u"},
        {"Seuil Edge": "> +6.0 %", "Paris pris": 222, "Réussite": "55.0 %", "Cote moyenne": 1.98, "Profit net": "+12.40 u", "ROI": "+5.59 %", "Drawdown Max": "8.90 u"},
        {"Seuil Edge": "> +8.0 % (Défaut)", "Paris pris": 180, "Réussite": "56.1 %", "Cote moyenne": 2.00, "Profit net": "+16.80 u", "ROI": "+9.34 %", "Drawdown Max": "9.65 u"},
        {"Seuil Edge": "> +10.0 %", "Paris pris": 136, "Réussite": "60.3 %", "Cote moyenne": 2.02, "Profit net": "+24.46 u", "ROI": "+17.99 %", "Drawdown Max": "5.00 u"},
        {"Seuil Edge": "> +12.0 %", "Paris pris": 106, "Réussite": "63.2 %", "Cote moyenne": 2.04, "Profit net": "+26.40 u", "ROI": "+24.91 %", "Drawdown Max": "3.46 u"},
    ])
    st.dataframe(roi_data, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🔍 Graphiques générés par le pipeline (SHAP & Calibration)")
    png_files = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
    if png_files:
        cols_img = st.columns(min(2, len(png_files)))
        for idx, img_path in enumerate(png_files):
            with cols_img[idx % len(cols_img)]:
                st.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), use_container_width=True)
    else:
        st.info("Aucun graphique PNG trouvé dans `reports/figures/`. Lance `python -m src.model` pour les régénérer.")