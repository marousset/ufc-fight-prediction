import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import requests
from bs4 import BeautifulSoup

WIKI_EVENTS_URL = "https://en.wikipedia.org/wiki/List_of_UFC_events"
HEADERS = {"User-Agent": "UFC-Prediction-Student-Project/1.0 (contact: local-cli)"}


def get_latest_local_date(raw_dir: Path) -> pd.Timestamp:
    """Détecte la dernière date enregistrée (priorité à recent_fights.csv, sinon ufc-master.csv)."""
    recent_csv = raw_dir / "recent_fights.csv"
    if recent_csv.exists():
        df_rec = pd.read_csv(recent_csv)
        if not df_rec.empty:
            d_col = "Date" if "Date" in df_rec.columns else "date"
            max_rec = pd.to_datetime(df_rec[d_col], errors="coerce").max()
            if pd.notna(max_rec):
                return max_rec

    candidates = sorted(raw_dir.glob("*.csv"))
    main_csv = [c for c in candidates if c.name != "recent_fights.csv"]
    if not main_csv:
        raise FileNotFoundError("Aucun fichier principal (ufc-master.csv) trouvé dans data/raw/.")

    df = pd.read_csv(main_csv[0])
    date_col = "Date" if "Date" in df.columns else "date"
    return pd.to_datetime(df[date_col], errors="coerce").max()


def map_finish(method_text: str) -> str:
    """Convertit la méthode Wikipédia en format standard (KO/TKO, SUB, U-DEC, S-DEC, M-DEC)."""
    m = method_text.strip().upper()
    if "KO" in m:
        return "KO/TKO"
    if "SUBMISSION" in m or m.startswith("SUB"):
        return "SUB"
    if "UNANIMOUS" in m:
        return "U-DEC"
    if "SPLIT" in m:
        return "S-DEC"
    if "MAJORITY" in m:
        return "M-DEC"
    if "DECISION" in m:
        return "U-DEC"
    return ""


def parse_event_results(event_url: str, event_date: str) -> list[dict]:
    """Extrait la carte des résultats d'une page événement UFC sur Wikipédia."""
    resp = requests.get(event_url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    fights = []
    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            cols = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            if len(cols) >= 5 and any(c.lower().startswith("def") for c in cols[1:4]):
                def_idx = next(i for i, c in enumerate(cols[1:4], start=1) if c.lower().startswith("def"))
                weight_class = re.sub(r"\[.*?\]", "", cols[0]).strip() if def_idx >= 2 else ""
                winner = re.sub(r"\[.*?\]|\(.*?\)", "", cols[def_idx - 1]).strip()
                loser = re.sub(r"\[.*?\]|\(.*?\)", "", cols[def_idx + 1]).strip() if def_idx + 1 < len(cols) else ""
                raw_method = re.sub(r"\[.*?\]", "", cols[def_idx + 2]).strip() if def_idx + 2 < len(cols) else ""
                raw_round = re.sub(r"\[.*?\]", "", cols[def_idx + 3]).strip() if def_idx + 3 < len(cols) else ""
                finish_round = int(raw_round) if raw_round.isdigit() else None
                finish = map_finish(raw_method)

                if not winner or not loser or not finish:
                    continue

                is_title = (
                    "championship" in weight_class.lower()
                    or "(c)" in cols[def_idx - 1].lower()
                    or (def_idx + 1 < len(cols) and "(c)" in cols[def_idx + 1].lower())
                )
                no_of_rounds = 5 if (len(fights) == 0 or is_title) else 3
                clean_wc = re.sub(r"Championship.*", "", weight_class, flags=re.IGNORECASE).strip()

                fights.append({
                    "Date": event_date,
                    "RedFighter": winner,
                    "BlueFighter": loser,
                    "Winner": "Red",
                    "Finish": finish,
                    "FinishRound": finish_round,
                    "WeightClass": clean_wc,
                    "NumberOfRounds": no_of_rounds,
                })
        if fights:
            break
    return fights


def extract_events_from_soup(soup: BeautifulSoup, cutoff: pd.Timestamp, today: pd.Timestamp) -> list[tuple[str, str, str]]:
    """Parcourt tous les tableaux de la liste d'événements pour extraire (date, nom, url)."""
    found: dict[tuple[str, str], str] = {}

    for table in soup.find_all("table"):
        for tr in table.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) < 2:
                continue

            ev_date = pd.NaT
            ev_name = ""
            ev_url = None

            for td in tds:
                txt = re.sub(r"\[.*?\]", "", td.get_text(" ", strip=True)).strip()
                if pd.isna(ev_date):
                    parsed_dt = pd.to_datetime(txt, errors="coerce")
                    if pd.notna(parsed_dt) and 2020 <= parsed_dt.year <= today.year + 1:
                        ev_date = parsed_dt
                link = td.find("a", href=True)
                if link and not ev_url and "/wiki/" in link["href"]:
                    ev_name = link.get_text(" ", strip=True) or txt
                    ev_url = urljoin(WIKI_EVENTS_URL, link["href"])

            if pd.notna(ev_date) and cutoff < ev_date <= today and ev_url:
                key = (ev_date.strftime("%Y-%m-%d"), ev_name)
                found[key] = ev_url

    return sorted([(d, n, u) for (d, n), u in found.items()], key=lambda x: x[0])


def sync_recent_fights(
    raw_dir: str | Path = "data/raw",
    min_date: str | None = None,
    retrain: bool = False,
) -> int:
    raw_path = Path(raw_dir)
    cutoff = pd.Timestamp(min_date) if min_date else get_latest_local_date(raw_path)
    today = pd.Timestamp.today().normalize()

    print(f"🔎 Recherche des nouveaux événements UFC après le {cutoff.date()} (jusqu'au {today.date()})...")
    resp = requests.get(WIKI_EVENTS_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    events_to_fetch = extract_events_from_soup(soup, cutoff, today)
    if not events_to_fetch:
        print("✅ Base déjà à jour : aucun nouvel événement UFC trouvé.")
        return 0

    print(f"📅 {len(events_to_fetch)} nouvel(aux) événement(s) trouvé(s).")
    all_new_fights = []
    for ev_date, ev_name, ev_url in events_to_fetch:
        try:
            ev_fights = parse_event_results(ev_url, ev_date)
            print(f"  • {ev_date} | {ev_name:<35} -> {len(ev_fights)} combats")
            all_new_fights.extend(ev_fights)
            time.sleep(0.5)
        except Exception as exc:
            print(f"  ⚠️ Erreur sur {ev_name} : {exc}")

    if not all_new_fights:
        print("Aucun nouveau combat extrait (les résultats Wikipédia ne sont peut-être pas encore publiés).")
        return 0

    out_path = raw_path / "recent_fights.csv"
    df_new = pd.DataFrame(all_new_fights)

    if out_path.exists():
        df_old = pd.read_csv(out_path)
        before_count = len(df_old)
        df_combined = pd.concat([df_old, df_new], ignore_index=True).drop_duplicates(
            subset=["Date", "RedFighter", "BlueFighter"], keep="last"
        )
    else:
        before_count = 0
        df_combined = df_new.drop_duplicates(subset=["Date", "RedFighter", "BlueFighter"], keep="last")

    df_combined = df_combined.sort_values("Date").reset_index(drop=True)
    df_combined.to_csv(out_path, index=False)
    added = max(0, len(df_combined) - before_count)
    print(f"\n✅ {added} nouveau(x) combat(s) ajouté(s) (Total recent_fights.csv : {len(df_combined)})")

    if retrain and added > 0:
        print("\n🔄 Nouveaux combats détectés -> Lancement automatique du réentraînement du modèle...")
        from src.model import run_training_pipeline
        run_training_pipeline()

    return added


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synchroniser les combats UFC récents dans data/raw/recent_fights.csv")
    parser.add_argument("--since", default=None, help="Forcer une date de départ YYYY-MM-DD")
    parser.add_argument("--retrain", action="store_true", help="Réentraîner le modèle si de nouveaux combats sont ajoutés")
    args = parser.parse_args()
    sync_recent_fights(min_date=args.since, retrain=args.retrain)