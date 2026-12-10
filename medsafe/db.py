"""Build data/medsafe.db from the three sources. Run: python -m medsafe.db"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from medsafe.checks import hindi_explanation, ingredient_key, norm

DATA = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA / "medsafe.db"
MEDICINES_URL = "https://huggingface.co/datasets/dmedhi/indian-medicines/resolve/main/data/train-00000-of-00001.parquet"

# Our field -> column name in the Medicines Watch CSV.
ALERT_COLUMNS = {
    "brand": "brand",
    "product": "product",
    "batch": "batch",
    "manufacturer": "manufacturer",
    "reason": "reason",
    "lab": "reported_by",
    "date": "date",
    "source": "source",
}


def load_alerts(path):
    raw = pd.read_csv(path)
    missing = [c for c in ALERT_COLUMNS.values() if c not in raw.columns]
    if missing:
        sys.exit(f"Alerts CSV is missing {missing}. Its columns are: {list(raw.columns)}\n"
                 f"Edit ALERT_COLUMNS in medsafe/db.py to match.")
    df = raw[list(ALERT_COLUMNS.values())].set_axis(list(ALERT_COLUMNS), axis=1)
    df = df[df["source"] != "fdc-ban"].dropna(subset=["batch"])  # ban rows have no batch; the ban list covers them
    # Most rows leave brand empty and name the medicine in product, e.g. "Paracetamol Tablets (WINCOLD Z)".
    df["brand"] = (df["brand"].fillna("") + " " + df["product"].fillna("")).str.strip()
    df["batch_norm"] = df["batch"].map(norm)
    return df


def load_banned(path):
    # One row per banned combination, written like the medicine data: "Aceclofenac (50mg) + Paracetamol (125mg)".
    # Leave out the brackets to ban the combination at any strength. Rows with no ingredients
    # (drug classes, conditions, lifted bans) are kept for reference but never match.
    df = pd.read_csv(path)
    df["ingredient_key"] = df["ingredients"].dropna().map(ingredient_key)
    return df


def load_medicines(src=MEDICINES_URL, terms_csv=DATA / "hindi_terms.csv"):
    df = pd.read_parquet(src).drop(columns="image_url")
    df["ingredient_key"] = df["composition"].map(ingredient_key)
    t = pd.read_csv(terms_csv)
    terms = dict(zip(t["english"].str.lower().str.split().str.join(" "), t["hindi"]))
    df["hindi"] = [hindi_explanation(u, s, terms) for u, s in zip(df["uses"], df["side_effects"])]
    print(f"Hindi text for {df['hindi'].notna().sum()} of {len(df)} medicines")
    return df


def build(alerts_csv=DATA / "medicines_watch.csv", banned_csv=DATA / "banned_fdc.csv",
          db_path=DB_PATH, medicines_src=MEDICINES_URL):
    tables = {"medicines": load_medicines(medicines_src), "banned": load_banned(banned_csv)}
    if Path(alerts_csv).exists():
        tables["alerts"] = load_alerts(alerts_csv)
    else:
        print(f"No {alerts_csv}: batch check will be empty until you download Medicines Watch.")
        tables["alerts"] = pd.DataFrame(columns=[*ALERT_COLUMNS, "batch_norm"])
    with sqlite3.connect(db_path) as con:
        for name, df in tables.items():
            df.to_sql(name, con, if_exists="replace", index=False)
            print(f"{name}: {len(df)} rows")
        con.execute("CREATE INDEX IF NOT EXISTS alerts_batch ON alerts(batch_norm)")
        con.execute("CREATE INDEX IF NOT EXISTS banned_key ON banned(ingredient_key)")


if __name__ == "__main__":
    build()
