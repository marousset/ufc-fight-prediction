import re
from pathlib import Path
import numpy as np
import pandas as pd


def parse_height_to_cm(val) -> float:
    """Convertit une taille ('6\' 2\"', '188', etc.) en centimètres."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val) if val > 100 else round(float(val) * 2.54, 2)
    s = str(val).strip()
    match = re.match(r"(\d+)\s*'\s*(\d+)", s)
    if match:
        feet, inches = int(match.group(1)), int(match.group(2))
        return round((feet * 12 + inches) * 2.54, 2)
    num = re.findall(r"[\d.]+", s)
    if num:
        v = float(num[0])
        return v if v > 100 else round(v * 2.54, 2)
    return np.nan


def parse_reach_to_cm(val) -> float:
    """Convertit une allonge ('74\"', '188', etc.) en centimètres."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val) if val > 100 else round(float(val) * 2.54, 2)
    s = str(val).strip().replace('"', "")
    num = re.findall(r"[\d.]+", s)
    if num:
        v = float(num[0])
        return v if v > 100 else round(v * 2.54, 2)
    return np.nan


def parse_pct(val) -> float:
    """Convertit un pourcentage ('45%', 45, 0.45) en proportion [0, 1]."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, str):
        val = val.replace("%", "").strip()
    try:
        v = float(val)
        return v / 100.0 if v > 1.0 else v
    except ValueError:
        return np.nan


def normalize_finish_method(val):
    """Normalise la méthode de fin en 3 classes : KO/TKO, Submission, Decision."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().upper()
    if "KO" in s:
        return "KO/TKO"
    if "SUB" in s:
        return "Submission"
    if "DEC" in s:
        return "Decision"
    return np.nan


def normalize_stance(val):
    """Harmonise la garde d'un combattant (Orthodox, Southpaw, Switch, etc.)."""
    if pd.isna(val):
        return np.nan
    s = str(val).strip().title()
    return s if s and s.lower() != "nan" else np.nan


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonise les noms de colonnes des principaux datasets UFC (ufc-master.csv / recent_fights.csv)."""
    df = df.copy()
    col_map = {
        "Date": "date",
        "RedFighter": "R_fighter",
        "BlueFighter": "B_fighter",
        "RedOdds": "R_odds",
        "BlueOdds": "B_odds",
        "Finish": "finish",
        "FinishRound": "finish_round",
        "finish_round": "finish_round",
        "WeightClass": "weight_class",
        "weightClass": "weight_class",
        "NumberOfRounds": "no_of_rounds",
        "RedStance": "R_Stance",
        "BlueStance": "B_Stance",
        "R_stance": "R_Stance",
        "B_stance": "B_Stance",
        "R_KO_odds": "r_ko_odds",
        "B_KO_odds": "b_ko_odds",
        "R_Sub_odds": "r_sub_odds",
        "B_Sub_odds": "b_sub_odds",
        "R_Dec_odds": "r_dec_odds",
        "B_Dec_odds": "b_dec_odds",
        "R_Reach_cms": "R_reach_cms",
        "B_Reach_cms": "B_reach_cms",
        "RedReachCms": "R_reach_cms",
        "BlueReachCms": "B_reach_cms",
        "R_Reach": "R_reach_cms",
        "B_Reach": "B_reach_cms",
        "R_Height_cms": "R_height_cms",
        "B_Height_cms": "B_height_cms",
        "RedHeightCms": "R_height_cms",
        "BlueHeightCms": "B_height_cms",
        "R_Height": "R_height_cms",
        "B_Height": "B_height_cms",
        "R_Age": "R_age",
        "B_Age": "B_age",
        "RedAge": "R_age",
        "BlueAge": "B_age",
        "R_avg_SIG_STR_pct": "R_sig_str_acc",
        "B_avg_SIG_STR_pct": "B_sig_str_acc",
        "RedAvgSigStrPct": "R_sig_str_acc",
        "BlueAvgSigStrPct": "B_sig_str_acc",
        "R_avg_SIG_STR_landed": "R_sig_str_landed",
        "B_avg_SIG_STR_landed": "B_sig_str_landed",
        "RedAvgSigStrLanded": "R_sig_str_landed",
        "BlueAvgSigStrLanded": "B_sig_str_landed",
        "R_avg_opp_SIG_STR_pct": "R_opp_sig_str_acc",
        "B_avg_opp_SIG_STR_pct": "B_opp_sig_str_acc",
        "R_avg_TD_pct": "R_td_acc",
        "B_avg_TD_pct": "B_td_acc",
        "RedAvgTDPct": "R_td_acc",
        "BlueAvgTDPct": "B_td_acc",
        "R_avg_TD_landed": "R_td_landed",
        "B_avg_TD_landed": "B_td_landed",
        "RedAvgTDLanded": "R_td_landed",
        "BlueAvgTDLanded": "B_td_landed",
        "R_avg_SUB_ATT": "R_sub_att",
        "B_avg_SUB_ATT": "B_sub_att",
        "RedAvgSubAtt": "R_sub_att",
        "BlueAvgSubAtt": "B_sub_att",
        "R_avg_opp_TD_pct": "R_opp_td_acc",
        "B_avg_opp_TD_pct": "B_opp_td_acc",
        "R_SIG_STR_pct": "R_fight_str_acc",
        "B_SIG_STR_pct": "B_fight_str_acc",
        "R_TD_pct": "R_fight_td_acc",
        "B_TD_pct": "B_fight_td_acc",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    return df


def load_and_clean_data(raw_path: str | Path) -> pd.DataFrame:
    """Charge, fusionne recent_fights.csv si présent, nettoie et trie chronologiquement le dataset UFC."""
    raw_file = Path(raw_path)
    df = pd.read_csv(raw_file)
    df = standardize_columns(df)

    recent_file = raw_file.parent / "recent_fights.csv"
    if recent_file.exists():
        df_recent = pd.read_csv(recent_file)
        if not df_recent.empty:
            df_recent = standardize_columns(df_recent)
            df = pd.concat([df, df_recent], ignore_index=True)
            print(f"   + Fusion avec {recent_file.name} ({len(df_recent)} combats ajoutés)")

    required = ["R_fighter", "B_fighter", "Winner", "date"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Colonnes obligatoires manquantes : {missing}. "
            f"Colonnes trouvées dans le CSV : {list(df.columns[:15])}"
        )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "R_fighter", "B_fighter", "Winner"]).copy()

    df["R_fighter"] = df["R_fighter"].astype(str).str.strip()
    df["B_fighter"] = df["B_fighter"].astype(str).str.strip()
    df["Winner"] = df["Winner"].astype(str).str.strip()

    valid_winners = (
        df["Winner"].isin(["Red", "Blue"])
        | (df["Winner"] == df["R_fighter"])
        | (df["Winner"] == df["B_fighter"])
    )
    df = df[valid_winners].copy()

    df["red_wins"] = np.where(
        (df["Winner"] == "Red") | (df["Winner"] == df["R_fighter"]),
        1,
        0,
    )

    if "finish" in df.columns:
        df["finish_method"] = df["finish"].apply(normalize_finish_method)
    else:
        df["finish_method"] = np.nan

    if "weight_class" in df.columns:
        df["weight_class"] = df["weight_class"].apply(
            lambda x: str(x).strip() if pd.notna(x) and str(x).strip() != "" else np.nan
        )
    else:
        df["weight_class"] = np.nan

    if "no_of_rounds" in df.columns:
        df["no_of_rounds"] = pd.to_numeric(df["no_of_rounds"], errors="coerce")
    else:
        df["no_of_rounds"] = np.nan

    if "finish_round" in df.columns:
        df["finish_round"] = pd.to_numeric(df["finish_round"], errors="coerce")
    else:
        df["finish_round"] = np.nan

    for side in ["R", "B"]:
        if f"{side}_Stance" in df.columns:
            df[f"{side}_Stance"] = df[f"{side}_Stance"].apply(normalize_stance)
        else:
            df[f"{side}_Stance"] = np.nan

        if f"{side}_reach_cms" in df.columns:
            df[f"{side}_reach_cms"] = df[f"{side}_reach_cms"].apply(parse_reach_to_cm)
        else:
            df[f"{side}_reach_cms"] = np.nan

        if f"{side}_height_cms" in df.columns:
            df[f"{side}_height_cms"] = df[f"{side}_height_cms"].apply(parse_height_to_cm)
        else:
            df[f"{side}_height_cms"] = np.nan

        for num_col in ["age", "sig_str_landed", "td_landed", "sub_att"]:
            full_col = f"{side}_{num_col}"
            if full_col in df.columns:
                df[full_col] = pd.to_numeric(df[full_col], errors="coerce")
            else:
                df[full_col] = np.nan

        for stat_col in ["fight_str_acc", "fight_td_acc", "sig_str_acc", "opp_sig_str_acc", "td_acc", "opp_td_acc"]:
            full_col = f"{side}_{stat_col}"
            if full_col in df.columns:
                df[full_col] = df[full_col].apply(parse_pct)

    df = df.drop_duplicates(subset=["date", "R_fighter", "B_fighter"], keep="first")
    df = df.sort_values("date").reset_index(drop=True)
    df["fight_id"] = df.index

    return df