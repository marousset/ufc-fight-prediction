import argparse
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd

from src.features import (
    METHOD_CLASSES,
    build_method_features_row,
    compute_opposite_stance,
    encode_southpaw_score,
)


def parse_single_odds_to_decimal(val_str: str) -> float:
    """Convertit une cote américaine (-150/+130) ou décimale (1.67/2.30) en décimale."""
    o = float(val_str.strip())
    if o == 0:
        return np.nan
    if o <= -100:
        return 1.0 + (100.0 / abs(o))
    if o >= 100:
        return 1.0 + (o / 100.0)
    if o > 1.0:
        return o
    return np.nan


def evaluate_value_signal(
    fighter_a: str,
    fighter_b: str,
    prob_a: float,
    prob_b: float,
    dec_a: float,
    dec_b: float,
    min_edge: float = 0.08,
    max_odds: float = 2.50,
) -> str | None:
    """Applique la règle du backtest (Edge > +8% et cote <= 2.50) si les cotes sont fournies."""
    if pd.isna(dec_a) or pd.isna(dec_b) or dec_a <= 1.0 or dec_b <= 1.0:
        return None

    inv_a, inv_b = 1.0 / dec_a, 1.0 / dec_b
    p_book_a = inv_a / (inv_a + inv_b)
    p_book_b = 1.0 - p_book_a

    edge_a = prob_a - p_book_a
    edge_b = prob_b - p_book_b

    if edge_a >= edge_b and edge_a > min_edge:
        if dec_a <= max_odds:
            return f"🔥 VALUE BET : {fighter_a} @ {dec_a:.2f} (Edge +{edge_a*100:.1f}% | Book {p_book_a:.1%})"
        return f"⚠️  Edge +{edge_a*100:.1f}% sur {fighter_a} (@ {dec_a:.2f}), mais cote > {max_odds:.2f} (hors filtre)"

    if edge_b > edge_a and edge_b > min_edge:
        if dec_b <= max_odds:
            return f"🔥 VALUE BET : {fighter_b} @ {dec_b:.2f} (Edge +{edge_b*100:.1f}% | Book {p_book_b:.1%})"
        return f"⚠️  Edge +{edge_b*100:.1f}% sur {fighter_b} (@ {dec_b:.2f}), mais cote > {max_odds:.2f} (hors filtre)"

    return f"Pas de value (meilleur edge : {max(edge_a, edge_b)*100:+.1f}%)"


def get_latest_fighter_profile(history_df: pd.DataFrame, fighter_name: str) -> pd.Series:
    """Récupère l'état statistique le plus récent d'un combattant après son dernier combat."""
    clean_query = fighter_name.strip().lower()
    fighters_lower = history_df["fighter"].astype(str).str.strip().str.lower()
    matches = history_df[fighters_lower == clean_query]

    if matches.empty:
        partial = history_df[fighters_lower.str.contains(clean_query, regex=False, na=False)]
        unique_names = sorted(partial["fighter"].dropna().unique().tolist())
        if len(unique_names) == 1:
            matches = history_df[history_df["fighter"] == unique_names[0]]
        else:
            suggestions = unique_names[:5]
            hint = f" Suggestions proches : {suggestions}" if suggestions else ""
            raise ValueError(f"Combattant introuvable dans la base : '{fighter_name}'.{hint}")

    last = matches.sort_values(["date", "fight_id"]).iloc[-1]
    total_fights = int(last["pre_fights"]) + 1
    total_wins = float(last["pre_wins"]) + int(last["won"])
    win_rate = total_wins / total_fights

    streak = int(last["pre_win_streak"])
    if int(last["won"]) == 1:
        streak = streak + 1 if streak >= 0 else 1
    else:
        streak = streak - 1 if streak <= 0 else -1

    def _update_avg(prev_avg, prev_n, new_val):
        if pd.isna(new_val):
            return prev_avg
        if pd.isna(prev_avg) or prev_n == 0:
            return new_val
        return (prev_avg * prev_n + new_val) / (prev_n + 1)

    def _post_method_rate(pre_count_col: str, outcome_col: str, fallback_rate_col: str) -> float:
        if (
            pre_count_col in last
            and outcome_col in last
            and pd.notna(last[pre_count_col])
            and pd.notna(last[outcome_col])
        ):
            return (float(last[pre_count_col]) + int(last[outcome_col])) / total_fights
        if fallback_rate_col in last and pd.notna(last[fallback_rate_col]):
            return float(last[fallback_rate_col])
        return 0.0

    updated_elo = float(last["post_elo"]) if "post_elo" in last and pd.notna(last["post_elo"]) else 1500.0
    recent_wr3 = (
        float(last["post_recent_win_rate_3"])
        if "post_recent_win_rate_3" in last and pd.notna(last["post_recent_win_rate_3"])
        else win_rate
    )
    recent_fin3 = (
        float(last["post_recent_finish_rate_3"])
        if "post_recent_finish_rate_3" in last and pd.notna(last["post_recent_finish_rate_3"])
        else 0.0
    )

    return pd.Series({
        "fighter": last["fighter"],
        "weight_class": last.get("weight_class"),
        "stance": last.get("stance"),
        "pre_elo": updated_elo,
        "reach_cms": last["reach_cms"],
        "height_cms": last["height_cms"],
        "age": last["age"],
        "pre_fights": total_fights,
        "pre_win_rate": win_rate,
        "pre_recent_win_rate_3": recent_wr3,
        "pre_recent_finish_rate_3": recent_fin3,
        "pre_win_streak": streak,
        "pre_str_acc": _update_avg(last["pre_str_acc"], last["pre_fights"], last.get("fight_str_acc")),
        "pre_str_def": _update_avg(last["pre_str_def"], last["pre_fights"], last.get("fight_str_def")),
        "pre_sig_str_landed": last.get("pre_sig_str_landed"),
        "pre_td_acc": _update_avg(last["pre_td_acc"], last["pre_fights"], last.get("fight_td_acc")),
        "pre_td_def": _update_avg(last["pre_td_def"], last["pre_fights"], last.get("fight_td_def")),
        "pre_td_landed": last.get("pre_td_landed"),
        "pre_sub_att": last.get("pre_sub_att"),
        "days_since_last_fight": 120.0,
        "pre_ko_win_rate": _post_method_rate("pre_ko_wins", "won_ko", "pre_ko_win_rate"),
        "pre_sub_win_rate": _post_method_rate("pre_sub_wins", "won_sub", "pre_sub_win_rate"),
        "pre_dec_win_rate": _post_method_rate("pre_dec_wins", "won_dec", "pre_dec_win_rate"),
        "pre_ko_loss_rate": _post_method_rate("pre_ko_losses", "lost_ko", "pre_ko_loss_rate"),
        "pre_sub_loss_rate": _post_method_rate("pre_sub_losses", "lost_sub", "pre_sub_loss_rate"),
        "pre_dec_loss_rate": _post_method_rate("pre_dec_losses", "lost_dec", "pre_dec_loss_rate"),
    })


def _load_history_with_divisions(processed_dir: str | Path = "data/processed") -> pd.DataFrame:
    processed_path = Path(processed_dir)
    history_df = pd.read_csv(processed_path / "ufc_fighter_history.csv")

    if "weight_class" not in history_df.columns or history_df["weight_class"].isna().all():
        raw_dir = processed_path.parent / "raw"
        candidates = sorted(raw_dir.glob("*.csv"))
        if candidates:
            raw_df = pd.read_csv(candidates[0], usecols=["date", "R_fighter", "B_fighter", "weight_class"])
            raw_df["date"] = pd.to_datetime(raw_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")

            red = raw_df[["date", "R_fighter", "weight_class"]].rename(columns={"R_fighter": "fighter"})
            blue = raw_df[["date", "B_fighter", "weight_class"]].rename(columns={"B_fighter": "fighter"})
            wc_map = pd.concat([red, blue], ignore_index=True)
            wc_map["fighter"] = wc_map["fighter"].astype(str).str.strip()
            wc_map = wc_map.dropna(subset=["date", "fighter", "weight_class"]).drop_duplicates(
                subset=["date", "fighter"], keep="last"
            )

            history_df["date"] = pd.to_datetime(history_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
            history_df["fighter"] = history_df["fighter"].astype(str).str.strip()
            history_df = history_df.drop(columns=["weight_class"], errors="ignore").merge(
                wc_map, on=["date", "fighter"], how="left"
            )

    return history_df


def predict_matchup(
    fighter_a: str,
    fighter_b: str,
    rounds: int = 3,
    dec_a: float = np.nan,
    dec_b: float = np.nan,
    processed_dir: str | Path = "data/processed",
    artifact: dict | None = None,
    history_df: pd.DataFrame | None = None,
    verbose: bool = True,
) -> dict:
    if artifact is None:
        artifact = joblib.load(Path(processed_dir) / "ufc_winner_model.joblib")
    if history_df is None:
        history_df = _load_history_with_divisions(processed_dir)

    prof_a = get_latest_fighter_profile(history_df, fighter_a)
    prof_b = get_latest_fighter_profile(history_df, fighter_b)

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
    prob_a_boost = float(artifact["model"].predict_proba(X_imp)[0, 1])
    prob_a_lr = float(artifact["logreg"].predict_proba(row)[0, 1])
    w_boost = float(artifact.get("ensemble_weight", 0.85))
    prob_a_ens = w_boost * prob_a_boost + (1.0 - w_boost) * prob_a_lr
    prob_b_ens = 1.0 - prob_a_ens
    model_label = artifact.get("model_name", "XGBoost")

    div_a = prof_a.get("weight_class") if pd.notna(prof_a.get("weight_class")) else "Inconnue"
    div_b = prof_b.get("weight_class") if pd.notna(prof_b.get("weight_class")) else "Inconnue"
    bout_div = div_a if div_a != "Inconnue" else div_b

    st_a = prof_a.get("stance") if pd.notna(prof_a.get("stance")) else "?"
    st_b = prof_b.get("stance") if pd.notna(prof_b.get("stance")) else "?"

    labels_fr = {"KO/TKO": "KO / TKO", "Submission": "Soumission", "Decision": "Décision"}
    top_scenario = "N/A"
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

        scenarios = []
        for idx, cls_name in enumerate(m_classes):
            lib = labels_fr.get(cls_name, cls_name)
            scenarios.append((joint_a[idx], f"{prof_a['fighter'].split()[-1]} par {lib} ({joint_a[idx]:.1%})"))
            scenarios.append((joint_b[idx], f"{prof_b['fighter'].split()[-1]} par {lib} ({joint_b[idx]:.1%})"))
        top_scenario = max(scenarios, key=lambda x: x[0])[1]

    value_signal = evaluate_value_signal(
        prof_a["fighter"], prof_b["fighter"], prob_a_ens, prob_b_ens, dec_a, dec_b
    )

    if verbose:
        print(
            f"\n🥊 {prof_a['fighter']} ({div_a} | Elo {prof_a['pre_elo']:.0f} | {st_a}) "
            f"vs {prof_b['fighter']} ({div_b} | Elo {prof_b['pre_elo']:.0f} | {st_b}) [{rounds} rounds]"
        )
        if div_a != div_b and "Inconnue" not in (div_a, div_b):
            print(f"⚠️  Attention : catégories différentes ({div_a} vs {div_b}) — prédiction hors distribution.")
        print("-" * 74)
        print(f"{'Ensemble (XGB + LR)':<22}: {prof_a['fighter']} {prob_a_ens:.1%} | {prof_b['fighter']} {prob_b_ens:.1%}")
        print(f"{model_label:<22}: {prof_a['fighter']} {prob_a_boost:.1%} | {prof_b['fighter']} {1 - prob_a_boost:.1%}")
        print(f"Régression Logistique : {prof_a['fighter']} {prob_a_lr:.1%} | {prof_b['fighter']} {1 - prob_a_lr:.1%}")
        if value_signal:
            print(f"{'Détecteur Value Bet':<22}: {value_signal}")

        if joint_a is not None and joint_b is not None:
            col_a = f"Victoire {prof_a['fighter']}"
            col_b = f"Défaite ({prof_b['fighter']})"
            print("\n" + f"{'Méthode':<16} | {col_a:<26} | {col_b:<26}")
            print("-" * 74)
            for idx, cls_name in enumerate(m_classes):
                libelle = labels_fr.get(cls_name, cls_name)
                print(f"{libelle:<16} | {joint_a[idx]:>25.1%} | {joint_b[idx]:>25.1%}")

    favorite = prof_a["fighter"] if prob_a_ens >= prob_b_ens else prof_b["fighter"]
    fav_prob = max(prob_a_ens, prob_b_ens)

    return {
        "matchup": f"{prof_a['fighter']} vs {prof_b['fighter']}",
        "division": bout_div,
        "rounds": rounds,
        "favorite": favorite,
        "fav_prob": fav_prob,
        "top_scenario": top_scenario,
        "value_signal": value_signal,
    }


def parse_card_entry(entry: str) -> dict:
    """
    Parse une ligne de carte UFC au format :
      'Combattant A vs Combattant B[:5][@coteA/coteB]'
    Exemples :
      - 'makhachev vs tsarukyan:5'
      - 'pereira vs ankalaev:5@1.65/2.30'
      - 'oliveira vs chandler'
    """
    raw = entry.strip()
    dec_a, dec_b = np.nan, np.nan
    if "@" in raw:
        raw, odds_part = raw.split("@", 1)
        if "/" not in odds_part:
            raise ValueError(f"Cotes invalides dans '{entry}'. Utilise '@coteA/coteB' (ex: '@1.65/2.30').")
        oa_str, ob_str = odds_part.split("/", 1)
        dec_a = parse_single_odds_to_decimal(oa_str)
        dec_b = parse_single_odds_to_decimal(ob_str)

    rounds = 3
    if ":" in raw:
        raw, r_part = raw.rsplit(":", 1)
        r_clean = r_part.strip()
        if r_clean not in ("3", "5"):
            raise ValueError(f"Nombre de rounds invalide dans '{entry}' (:3 ou :5 attendu).")
        rounds = int(r_clean)

    parts = re.split(r"\s+vs\.?\s+", raw.strip(), maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(
            f"Format de combat invalide : '{entry}'. "
            "Attendu : 'Combattant A vs Combattant B[:5][@coteA/coteB]'"
        )

    return {
        "fighter_a": parts[0].strip(),
        "fighter_b": parts[1].strip(),
        "rounds": rounds,
        "dec_a": dec_a,
        "dec_b": dec_b,
    }


def predict_card(entries: list[str], processed_dir: str | Path = "data/processed") -> None:
    """Prédit l'ensemble des combats d'une carte UFC et affiche un tableau récapitulatif."""
    artifact = joblib.load(Path(processed_dir) / "ufc_winner_model.joblib")
    history_df = _load_history_with_divisions(processed_dir)

    summary_rows = []
    for entry in entries:
        try:
            parsed = parse_card_entry(entry)
            res = predict_matchup(
                fighter_a=parsed["fighter_a"],
                fighter_b=parsed["fighter_b"],
                rounds=parsed["rounds"],
                dec_a=parsed["dec_a"],
                dec_b=parsed["dec_b"],
                processed_dir=processed_dir,
                artifact=artifact,
                history_df=history_df,
                verbose=True,
            )
            summary_rows.append(res)
        except ValueError as err:
            print(f"\n⚠️  Combat ignoré ('{entry}') -> {err}")

    if not summary_rows:
        return

    print("\n" + "=" * 108)
    print("📋 RÉCAPITULATIF DE LA CARTE UFC")
    print("=" * 108)
    print(f"{'Combat':<36} | {'Rds':^3} | {'Favori (Ensemble)':<26} | {'Scénario #1':<31}")
    print("-" * 108)
    for r in summary_rows:
        fav_str = f"{r['favorite']} ({r['fav_prob']:.1%})"
        print(f"{r['matchup']:<36} | {r['rounds']:^3d} | {fav_str:<26} | {r['top_scenario']:<31}")
        if r["value_signal"]:
            print(f"   └─ Signal cotes : {r['value_signal']}")
    print("=" * 108)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="🥊 Prédire un combat ou une carte complète UFC (Vainqueur, Méthode & Value Bet).",
        epilog=(
            "Exemples d'utilisation :\n"
            '  python -m src.predict "makhachev" "tsarukyan" --rounds 5\n'
            '  python -m src.predict "makhachev" "tsarukyan" -r 5 --odds 1.75 2.15\n'
            '  python -m src.predict --card "makhachev vs tsarukyan:5@1.75/2.15" "pereira vs ankalaev:5"\n'
            "  python -m src.predict --card   (constructeur interactif de carte)\n"
            '  python -m src.predict -s "Lightweight"'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("fighters", nargs="*", help='Noms des deux combattants (ex: "makhachev" "tsarukyan")')
    parser.add_argument("-a", "--fighter-a", help="Nom du premier combattant")
    parser.add_argument("-b", "--fighter-b", help="Nom du second combattant")
    parser.add_argument("-r", "--rounds", type=int, choices=[3, 5], default=3, help="Nombre de rounds (3 ou 5)")
    parser.add_argument("--odds", nargs=2, metavar=("COTE_A", "COTE_B"), help="Cotes bookmakers (ex: 1.75 2.15)")
    parser.add_argument(
        "-c",
        "--card",
        nargs="*",
        help='Prédire une carte complète (ex: "makhachev vs tsarukyan:5@1.75/2.15" "oliveira vs chandler")',
    )
    parser.add_argument("-s", "--search", help="Rechercher par nom ou catégorie (ex: Lightweight, Pereira)")
    args = parser.parse_args()

    if args.search:
        history_df = _load_history_with_divisions()
        latest = history_df.dropna(subset=["fighter"]).drop_duplicates("fighter", keep="last")

        mask = latest["fighter"].str.contains(args.search, case=False, na=False)
        if "weight_class" in latest.columns:
            mask = mask | latest["weight_class"].astype(str).str.contains(args.search, case=False, na=False)

        matches = latest[mask].sort_values("fighter")
        if matches.empty:
            print("Aucun combattant trouvé.")
        else:
            for _, r in matches.iterrows():
                div = f" ({r['weight_class']})" if "weight_class" in r and pd.notna(r["weight_class"]) else ""
                elo_str = f" [Elo {r['post_elo']:.0f}]" if "post_elo" in r and pd.notna(r["post_elo"]) else ""
                print(f"- {r['fighter']}{div}{elo_str}")

    elif args.card is not None:
        card_entries = list(args.card)
        if not card_entries:
            print("📋 Constructeur interactif de carte UFC")
            print("Format : Combattant A vs Combattant B[:5][@coteA/coteB] (Entrée vide pour lancer)")
            while True:
                line = input(f"Combat #{len(card_entries) + 1} : ").strip()
                if not line:
                    break
                card_entries.append(line)

        if not card_entries:
            parser.error("Aucun combat saisi pour la carte.")
        predict_card(card_entries)

    else:
        fa = args.fighter_a or (args.fighters[0] if len(args.fighters) >= 1 else None)
        fb = args.fighter_b or (args.fighters[1] if len(args.fighters) >= 2 else None)
        rounds = args.rounds
        dec_a = parse_single_odds_to_decimal(args.odds[0]) if args.odds else np.nan
        dec_b = parse_single_odds_to_decimal(args.odds[1]) if args.odds else np.nan

        if not fa and not fb:
            print("🥊 Mode interactif — Prédiction de combat UFC")
            fa = input("Combattant A : ").strip()
            fb = input("Combattant B : ").strip()
            r_in = input("Nombre de rounds (3 ou 5, défaut 3) : ").strip()
            if r_in == "5":
                rounds = 5
            o_in = input("Cotes bookmakers optionnelles (ex: 1.75/2.15, sinon Entrée) : ").strip()
            if "/" in o_in:
                oa_s, ob_s = o_in.split("/", 1)
                dec_a = parse_single_odds_to_decimal(oa_s)
                dec_b = parse_single_odds_to_decimal(ob_s)

        if fa and fb:
            predict_matchup(fa, fb, rounds=rounds, dec_a=dec_a, dec_b=dec_b)
        else:
            parser.error('Indique deux combattants (ex: python -m src.predict "makhachev" "tsarukyan").')