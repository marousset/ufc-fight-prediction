import numpy as np
import pandas as pd


DIVISION_WEIGHT_LBS = {
    "strawweight": 115.0,
    "flyweight": 125.0,
    "bantamweight": 135.0,
    "featherweight": 145.0,
    "lightweight": 155.0,
    "welterweight": 170.0,
    "middleweight": 185.0,
    "light heavyweight": 205.0,
    "heavyweight": 265.0,
}

METHOD_CLASSES = ["KO/TKO", "Submission", "Decision"]

FEATURE_COLUMNS = [
    "diff_elo",
    "diff_reach",
    "diff_height",
    "diff_age",
    "diff_win_rate",
    "diff_recent_win_rate_3",
    "diff_recent_finish_rate_3",
    "diff_win_streak",
    "diff_experience",
    "diff_str_acc",
    "diff_str_def",
    "diff_str_landed",
    "diff_td_acc",
    "diff_td_def",
    "diff_td_landed",
    "diff_sub_att",
    "diff_days_rest",
    "diff_stance_southpaw",
    "is_opposite_stance",
]

METHOD_FEATURE_COLUMNS = [
    "w_pre_ko_win_rate",
    "w_pre_sub_win_rate",
    "w_pre_dec_win_rate",
    "w_pre_sig_str_landed",
    "w_pre_str_acc",
    "w_pre_td_landed",
    "w_pre_sub_att",
    "w_age",
    "l_pre_ko_loss_rate",
    "l_pre_sub_loss_rate",
    "l_pre_dec_loss_rate",
    "l_pre_str_def",
    "l_pre_td_def",
    "l_age",
    "wl_diff_elo",
    "wl_diff_reach",
    "wl_diff_age",
    "wl_diff_str_landed",
    "wl_diff_td_landed",
    "wl_diff_sub_att",
    "weight_lbs",
    "is_womens",
    "no_of_rounds",
]


def parse_division_features(weight_class) -> tuple[float, float]:
    """Convertit une catégorie UFC en (poids_en_lbs, is_womens)."""
    if pd.isna(weight_class):
        return np.nan, 0.0
    s = str(weight_class).strip().lower()
    is_womens = 1.0 if "women" in s else 0.0
    for div_name, lbs in sorted(DIVISION_WEIGHT_LBS.items(), key=lambda x: -len(x[0])):
        if div_name in s:
            return lbs, is_womens
    return np.nan, is_womens


def encode_southpaw_score(stance) -> float:
    """Encode la garde en score continu (Southpaw=1.0, Switch=0.5, Orthodox=0.0)."""
    if pd.isna(stance):
        return np.nan
    s = str(stance).strip().lower()
    if s == "southpaw":
        return 1.0
    if s == "switch":
        return 0.5
    if s in ("orthodox", "open stance", "sideways"):
        return 0.0
    return np.nan


def compute_opposite_stance(stance_a, stance_b) -> float:
    """Indique une opposition de garde fermée/ouverte (Orthodox vs Southpaw = 1.0)."""
    if pd.isna(stance_a) or pd.isna(stance_b):
        return np.nan
    a = str(stance_a).strip().lower()
    b = str(stance_b).strip().lower()
    return 1.0 if {a, b} == {"orthodox", "southpaw"} else 0.0


def compute_elo_ratings(
    df: pd.DataFrame,
    initial_elo: float = 1500.0,
    k_decision: float = 28.0,
    k_finish: float = 40.0,
    k_default: float = 32.0,
    mode: str = "legacy",
) -> pd.DataFrame:
    """
    Calcule les scores Elo pré-combat et post-combat dans l'ordre chronologique strict
    (zéro fuite future) :
    - mode='legacy' : comportement actuel (k_finish=40, k_decision=28, k_default=32).
    - mode='pure' : Elo classique (K majoré x1.35 sur les 3 premiers combats UFC).
    - mode='weighted_norm' : bonus dégressif selon le round (R1 > R2 > R3 > U-DEC > S-DEC)
                             normalisé en ligne par le taux de finish de la catégorie.
    """
    if mode not in ("legacy", "pure", "weighted_norm"):
        raise ValueError(f"mode Elo invalide : {mode!r} (attendu: 'legacy', 'pure' ou 'weighted_norm').")

    df_sorted = df.sort_values(["date", "fight_id"]).copy()
    elo_dict: dict[str, float] = {}
    fights_count: dict[str, int] = {}
    wc_fin_sum: dict[str, float] = {}
    wc_count: dict[str, float] = {}
    global_fin_sum = 10.0
    global_count = 20.0

    r_pre, b_pre, r_post, b_post = [], [], [], []

    for _, row in df_sorted.iterrows():
        rf, bf = row["R_fighter"], row["B_fighter"]
        elo_r = elo_dict.get(rf, initial_elo)
        elo_b = elo_dict.get(bf, initial_elo)

        r_pre.append(elo_r)
        b_pre.append(elo_b)

        method = row.get("finish_method", np.nan)
        exp_r = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_r) / 400.0))
        score_r = float(row["red_wins"])
        score_b = 1.0 - score_r

        if mode == "legacy":
            if method in ("KO/TKO", "Submission"):
                k = k_finish
            elif method == "Decision":
                k = k_decision
            else:
                k = k_default
            k_r, k_b = k, k
            mult = 1.0
        else:
            k_r = k_default * (1.35 if fights_count.get(rf, 0) < 3 else 1.0)
            k_b = k_default * (1.35 if fights_count.get(bf, 0) < 3 else 1.0)
            mult = 1.0

            if mode == "weighted_norm":
                raw_fin_val = row.get("finish", row.get("Finish", ""))
                raw_fin = str(raw_fin_val).upper() if pd.notna(raw_fin_val) else ""
                f_round = row.get("finish_round", np.nan)
                wc_val = row.get("weight_class", np.nan)
                wc_key = str(wc_val).strip() if pd.notna(wc_val) and str(wc_val).strip() else "Unknown"

                global_rate = global_fin_sum / global_count
                div_rate = (wc_fin_sum.get(wc_key, 0.0) + 10.0 * global_rate) / (wc_count.get(wc_key, 0.0) + 10.0)

                if method in ("KO/TKO", "Submission"):
                    round_bonus = 0.20
                    if pd.notna(f_round):
                        try:
                            round_bonus = {1: 0.35, 2: 0.22, 3: 0.12, 4: 0.08, 5: 0.05}.get(int(float(f_round)), 0.10)
                        except (TypeError, ValueError):
                            round_bonus = 0.20
                    norm_factor = global_rate / max(0.25, div_rate)
                    mult = 1.0 + round_bonus * norm_factor
                elif "S-DEC" in raw_fin or "M-DEC" in raw_fin:
                    mult = 0.85
                else:
                    mult = 1.0

        new_elo_r = elo_r + (k_r * mult) * (score_r - exp_r)
        new_elo_b = elo_b + (k_b * mult) * (score_b - (1.0 - exp_r))

        elo_dict[rf] = new_elo_r
        elo_dict[bf] = new_elo_b
        r_post.append(new_elo_r)
        b_post.append(new_elo_b)

        fights_count[rf] = fights_count.get(rf, 0) + 1
        fights_count[bf] = fights_count.get(bf, 0) + 1

        wc_val = row.get("weight_class", np.nan)
        wc_key = str(wc_val).strip() if pd.notna(wc_val) and str(wc_val).strip() else "Unknown"
        is_fin = 1.0 if method in ("KO/TKO", "Submission") else 0.0
        wc_fin_sum[wc_key] = wc_fin_sum.get(wc_key, 0.0) + is_fin
        wc_count[wc_key] = wc_count.get(wc_key, 0.0) + 1.0
        global_fin_sum += is_fin
        global_count += 1.0

    df_sorted["R_pre_elo"] = r_pre
    df_sorted["B_pre_elo"] = b_pre
    df_sorted["R_post_elo"] = r_post
    df_sorted["B_post_elo"] = b_post
    return df_sorted


def _compute_streak(won_series: pd.Series) -> list[int]:
    """Calcule la série de victoires (+) ou défaites (-) AVANT chaque combat."""
    streaks = []
    current = 0
    for won in won_series:
        streaks.append(current)
        if won == 1:
            current = current + 1 if current >= 0 else 1
        else:
            current = current - 1 if current <= 0 else -1
    return streaks


def build_pre_fight_history(df: pd.DataFrame, elo_mode: str = "legacy") -> pd.DataFrame:
    """
    Reconstruit l'historique de chaque combattant au format long afin de calculer
    ses statistiques cumulées STRICTEMENT AVANT chaque combat (zéro data leakage).
    """
    df_elo = compute_elo_ratings(df, mode=elo_mode)

    records = []
    for _, row in df_elo.iterrows():
        finish_method = row.get("finish_method", np.nan)
        for side, opp_side, won in [("R", "B", row["red_wins"]), ("B", "R", 1 - row["red_wins"])]:
            won_int = int(won)
            str_acc = row.get(f"{side}_fight_str_acc", np.nan)
            opp_str_acc = row.get(f"{opp_side}_fight_str_acc", np.nan)
            td_acc = row.get(f"{side}_fight_td_acc", np.nan)
            opp_td_acc = row.get(f"{opp_side}_fight_td_acc", np.nan)

            fallback_str_acc = row.get(f"{side}_sig_str_acc", np.nan)
            fallback_str_def = (
                1.0 - row[f"{side}_opp_sig_str_acc"]
                if pd.notna(row.get(f"{side}_opp_sig_str_acc", np.nan))
                else np.nan
            )
            fallback_td_acc = row.get(f"{side}_td_acc", np.nan)
            fallback_td_def = (
                1.0 - row[f"{side}_opp_td_acc"]
                if pd.notna(row.get(f"{side}_opp_td_acc", np.nan))
                else np.nan
            )

            won_ko = int(won_int == 1 and finish_method == "KO/TKO")
            won_sub = int(won_int == 1 and finish_method == "Submission")
            won_dec = int(won_int == 1 and finish_method == "Decision")

            records.append(
                {
                    "fight_id": row["fight_id"],
                    "date": row["date"],
                    "side": side,
                    "fighter": row[f"{side}_fighter"],
                    "weight_class": row.get("weight_class", np.nan),
                    "no_of_rounds": row.get("no_of_rounds", np.nan),
                    "stance": row.get(f"{side}_Stance", np.nan),
                    "pre_elo": row[f"{side}_pre_elo"],
                    "post_elo": row[f"{side}_post_elo"],
                    "won": won_int,
                    "won_finish": int(won_ko == 1 or won_sub == 1),
                    "won_ko": won_ko,
                    "won_sub": won_sub,
                    "won_dec": won_dec,
                    "lost_ko": int(won_int == 0 and finish_method == "KO/TKO"),
                    "lost_sub": int(won_int == 0 and finish_method == "Submission"),
                    "lost_dec": int(won_int == 0 and finish_method == "Decision"),
                    "reach_cms": row.get(f"{side}_reach_cms", np.nan),
                    "height_cms": row.get(f"{side}_height_cms", np.nan),
                    "age": row.get(f"{side}_age", np.nan),
                    "sig_str_landed": row.get(f"{side}_sig_str_landed", np.nan),
                    "td_landed": row.get(f"{side}_td_landed", np.nan),
                    "sub_att": row.get(f"{side}_sub_att", np.nan),
                    "fight_str_acc": str_acc,
                    "fight_str_def": (1.0 - opp_str_acc) if pd.notna(opp_str_acc) else np.nan,
                    "fight_td_acc": td_acc,
                    "fight_td_def": (1.0 - opp_td_acc) if pd.notna(opp_td_acc) else np.nan,
                    "fallback_str_acc": fallback_str_acc,
                    "fallback_str_def": fallback_str_def,
                    "fallback_td_acc": fallback_td_acc,
                    "fallback_td_def": fallback_td_def,
                }
            )

    long_df = pd.DataFrame(records).sort_values(["fighter", "date", "fight_id"]).reset_index(drop=True)

    long_df["reach_cms"] = long_df.groupby("fighter")["reach_cms"].transform(lambda s: s.ffill().bfill())
    long_df["height_cms"] = long_df.groupby("fighter")["height_cms"].transform(lambda s: s.ffill().bfill())
    long_df["stance"] = (
        long_df["stance"].astype("string").groupby(long_df["fighter"]).transform(lambda s: s.ffill().bfill())
    )

    for stat_col in ["sig_str_landed", "td_landed", "sub_att", "age"]:
        long_df[stat_col] = long_df.groupby("fighter")[stat_col].transform(lambda s: s.ffill())

    long_df["pre_fights"] = long_df.groupby("fighter").cumcount()
    long_df["pre_wins"] = long_df.groupby("fighter")["won"].transform(lambda s: s.cumsum().shift(1).fillna(0))
    long_df["pre_win_rate"] = np.where(
        long_df["pre_fights"] > 0,
        long_df["pre_wins"] / long_df["pre_fights"],
        0.5,
    )

    long_df["pre_recent_win_rate_3"] = (
        long_df.groupby("fighter")["won"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.5)
    )
    long_df["post_recent_win_rate_3"] = (
        long_df.groupby("fighter")["won"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )

    long_df["pre_recent_finish_rate_3"] = (
        long_df.groupby("fighter")["won_finish"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.0)
    )
    long_df["post_recent_finish_rate_3"] = (
        long_df.groupby("fighter")["won_finish"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )

    for raw_col, count_col, rate_col in [
        ("won_ko", "pre_ko_wins", "pre_ko_win_rate"),
        ("won_sub", "pre_sub_wins", "pre_sub_win_rate"),
        ("won_dec", "pre_dec_wins", "pre_dec_win_rate"),
        ("lost_ko", "pre_ko_losses", "pre_ko_loss_rate"),
        ("lost_sub", "pre_sub_losses", "pre_sub_loss_rate"),
        ("lost_dec", "pre_dec_losses", "pre_dec_loss_rate"),
    ]:
        long_df[count_col] = long_df.groupby("fighter")[raw_col].transform(lambda s: s.cumsum().shift(1).fillna(0))
        long_df[rate_col] = np.where(
            long_df["pre_fights"] > 0,
            long_df[count_col] / long_df["pre_fights"],
            0.0,
        )

    streaks = []
    for _, grp in long_df.groupby("fighter", sort=False):
        streaks.extend(_compute_streak(grp["won"]))
    long_df["pre_win_streak"] = streaks

    long_df["days_since_last_fight"] = (
        long_df.groupby("fighter")["date"].diff().dt.days.fillna(180)
    )

    for raw_col, fb_col, out_col in [
        ("fight_str_acc", "fallback_str_acc", "pre_str_acc"),
        ("fight_str_def", "fallback_str_def", "pre_str_def"),
        ("fight_td_acc", "fallback_td_acc", "pre_td_acc"),
        ("fight_td_def", "fallback_td_def", "pre_td_def"),
    ]:
        computed = long_df.groupby("fighter")[raw_col].transform(lambda s: s.expanding().mean().shift(1))
        long_df[out_col] = computed.fillna(long_df[fb_col])

    long_df["pre_sig_str_landed"] = long_df["sig_str_landed"]
    long_df["pre_td_landed"] = long_df["td_landed"]
    long_df["pre_sub_att"] = long_df["sub_att"]

    return long_df


def build_method_features_row(
    winner_prof: dict | pd.Series,
    loser_prof: dict | pd.Series,
    weight_class=None,
    no_of_rounds: float = 3.0,
) -> dict:
    """Construit le vecteur de features de méthode de victoire pour (Vainqueur, Perdant)."""
    weight_lbs, is_womens = parse_division_features(weight_class)
    return {
        "w_pre_ko_win_rate": winner_prof.get("pre_ko_win_rate", np.nan),
        "w_pre_sub_win_rate": winner_prof.get("pre_sub_win_rate", np.nan),
        "w_pre_dec_win_rate": winner_prof.get("pre_dec_win_rate", np.nan),
        "w_pre_sig_str_landed": winner_prof.get("pre_sig_str_landed", np.nan),
        "w_pre_str_acc": winner_prof.get("pre_str_acc", np.nan),
        "w_pre_td_landed": winner_prof.get("pre_td_landed", np.nan),
        "w_pre_sub_att": winner_prof.get("pre_sub_att", np.nan),
        "w_age": winner_prof.get("age", np.nan),
        "l_pre_ko_loss_rate": loser_prof.get("pre_ko_loss_rate", np.nan),
        "l_pre_sub_loss_rate": loser_prof.get("pre_sub_loss_rate", np.nan),
        "l_pre_dec_loss_rate": loser_prof.get("pre_dec_loss_rate", np.nan),
        "l_pre_str_def": loser_prof.get("pre_str_def", np.nan),
        "l_pre_td_def": loser_prof.get("pre_td_def", np.nan),
        "l_age": loser_prof.get("age", np.nan),
        "wl_diff_elo": winner_prof.get("pre_elo", np.nan) - loser_prof.get("pre_elo", np.nan),
        "wl_diff_reach": winner_prof.get("reach_cms", np.nan) - loser_prof.get("reach_cms", np.nan),
        "wl_diff_age": winner_prof.get("age", np.nan) - loser_prof.get("age", np.nan),
        "wl_diff_str_landed": winner_prof.get("pre_sig_str_landed", np.nan) - loser_prof.get("pre_sig_str_landed", np.nan),
        "wl_diff_td_landed": winner_prof.get("pre_td_landed", np.nan) - loser_prof.get("pre_td_landed", np.nan),
        "wl_diff_sub_att": winner_prof.get("pre_sub_att", np.nan) - loser_prof.get("pre_sub_att", np.nan),
        "weight_lbs": weight_lbs,
        "is_womens": is_womens,
        "no_of_rounds": float(no_of_rounds) if pd.notna(no_of_rounds) else 3.0,
    }


def create_differential_dataset(
    df: pd.DataFrame,
    random_state: int = 42,
    elo_mode: str = "legacy",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Assemble les profils pré-combat de A et B, permute aléatoirement 50 % des combats
    pour éviter le biais du coin rouge, et calcule les features différentielles (A - B).
    """
    long_df = build_pre_fight_history(df, elo_mode=elo_mode)

    red_stats = long_df[long_df["side"] == "R"].set_index("fight_id")
    blue_stats = long_df[long_df["side"] == "B"].set_index("fight_id")

    base_cols = ["fight_id", "date", "R_fighter", "B_fighter", "red_wins", "finish_method", "weight_class", "no_of_rounds"]
    existing_base_cols = [c for c in base_cols if c in df.columns]
    merged = df[existing_base_cols].copy().set_index("fight_id")

    for odds_col in ["R_odds", "B_odds", "r_ko_odds", "b_ko_odds", "r_sub_odds", "b_sub_odds", "r_dec_odds", "b_dec_odds"]:
        if odds_col in df.columns:
            merged[odds_col] = df.set_index("fight_id")[odds_col]

    stat_cols = [
        "pre_elo", "stance", "reach_cms", "height_cms", "age",
        "pre_fights", "pre_win_rate", "pre_recent_win_rate_3", "pre_recent_finish_rate_3",
        "pre_win_streak", "pre_str_acc", "pre_str_def", "pre_sig_str_landed",
        "pre_td_acc", "pre_td_def", "pre_td_landed", "pre_sub_att",
        "days_since_last_fight",
        "pre_ko_win_rate", "pre_sub_win_rate", "pre_dec_win_rate",
        "pre_ko_loss_rate", "pre_sub_loss_rate", "pre_dec_loss_rate",
    ]
    for c in stat_cols:
        merged[f"R_{c}"] = red_stats[c]
        merged[f"B_{c}"] = blue_stats[c]

    merged = merged.reset_index()

    rng = np.random.default_rng(random_state)
    swap = rng.random(len(merged)) < 0.5

    out = pd.DataFrame({
        "fight_id": merged["fight_id"],
        "date": merged["date"],
        "fighter_A": np.where(swap, merged["B_fighter"], merged["R_fighter"]),
        "fighter_B": np.where(swap, merged["R_fighter"], merged["B_fighter"]),
        "target": np.where(swap, 1 - merged["red_wins"], merged["red_wins"]),
        "finish_method": merged.get("finish_method", np.nan),
        "weight_class": merged.get("weight_class", np.nan),
        "no_of_rounds": merged.get("no_of_rounds", np.nan),
    })

    if "R_odds" in merged.columns and "B_odds" in merged.columns:
        out["odds_A"] = np.where(swap, merged["B_odds"], merged["R_odds"])
        out["odds_B"] = np.where(swap, merged["R_odds"], merged["B_odds"])

    for m_prefix in ["ko", "sub", "dec"]:
        r_col, b_col = f"r_{m_prefix}_odds", f"b_{m_prefix}_odds"
        if r_col in merged.columns and b_col in merged.columns:
            out[f"{m_prefix}_odds_A"] = np.where(swap, merged[b_col], merged[r_col])
            out[f"{m_prefix}_odds_B"] = np.where(swap, merged[r_col], merged[b_col])

    for c in stat_cols:
        out[f"A_{c}"] = np.where(swap, merged[f"B_{c}"], merged[f"R_{c}"])
        out[f"B_{c}"] = np.where(swap, merged[f"R_{c}"], merged[f"B_{c}"])

    out["diff_elo"] = out["A_pre_elo"] - out["B_pre_elo"]
    out["diff_reach"] = out["A_reach_cms"] - out["B_reach_cms"]
    out["diff_height"] = out["A_height_cms"] - out["B_height_cms"]
    out["diff_age"] = out["A_age"] - out["B_age"]
    out["diff_win_rate"] = out["A_pre_win_rate"] - out["B_pre_win_rate"]
    out["diff_recent_win_rate_3"] = out["A_pre_recent_win_rate_3"] - out["B_pre_recent_win_rate_3"]
    out["diff_recent_finish_rate_3"] = out["A_pre_recent_finish_rate_3"] - out["B_pre_recent_finish_rate_3"]
    out["diff_win_streak"] = out["A_pre_win_streak"] - out["B_pre_win_streak"]
    out["diff_experience"] = out["A_pre_fights"] - out["B_pre_fights"]
    out["diff_str_acc"] = out["A_pre_str_acc"] - out["B_pre_str_acc"]
    out["diff_str_def"] = out["A_pre_str_def"] - out["B_pre_str_def"]
    out["diff_str_landed"] = out["A_pre_sig_str_landed"] - out["B_pre_sig_str_landed"]
    out["diff_td_acc"] = out["A_pre_td_acc"] - out["B_pre_td_acc"]
    out["diff_td_def"] = out["A_pre_td_def"] - out["B_pre_td_def"]
    out["diff_td_landed"] = out["A_pre_td_landed"] - out["B_pre_td_landed"]
    out["diff_sub_att"] = out["A_pre_sub_att"] - out["B_pre_sub_att"]
    out["diff_days_rest"] = out["A_days_since_last_fight"] - out["B_days_since_last_fight"]

    sp_a = out["A_stance"].apply(encode_southpaw_score)
    sp_b = out["B_stance"].apply(encode_southpaw_score)
    out["diff_stance_southpaw"] = sp_a - sp_b
    out["is_opposite_stance"] = [
        compute_opposite_stance(sa, sb) for sa, sb in zip(out["A_stance"], out["B_stance"])
    ]

    return out, long_df


def build_method_training_dataset(diff_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Construit X_method et y_method (0=KO/TKO, 1=Submission, 2=Decision) orientés Vainqueur -> Perdant."""
    valid = diff_df[diff_df["finish_method"].isin(METHOD_CLASSES)].copy()
    class_to_idx = {label: i for i, label in enumerate(METHOD_CLASSES)}

    rows = []
    for _, r in valid.iterrows():
        w_prefix, l_prefix = ("A", "B") if int(r["target"]) == 1 else ("B", "A")
        w_prof = {col[2:]: r[col] for col in valid.columns if col.startswith(f"{w_prefix}_")}
        l_prof = {col[2:]: r[col] for col in valid.columns if col.startswith(f"{l_prefix}_")}
        rows.append(
            build_method_features_row(
                w_prof,
                l_prof,
                weight_class=r.get("weight_class", np.nan),
                no_of_rounds=r.get("no_of_rounds", 3.0),
            )
        )

    X_method = pd.DataFrame(rows, index=valid.index)[METHOD_FEATURE_COLUMNS]
    y_method = valid["finish_method"].map(class_to_idx).astype(int)
    return X_method, y_method