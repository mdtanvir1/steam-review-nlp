"""SQLite storage for the collected and processed data.

One database file holds every stage of the pipeline, from the sampling
frame to the modelling data, so the corpus can be queried with SQL and
shared as a single file.
"""
import sqlite3
from datetime import datetime, timezone

import pandas as pd


# Table name -> (CSV file in data/processed, unique key columns)
TABLES = {
    "sampling_frame":   ("sampling_frame.csv", None),
    "candidates":       ("ranked_candidates_full.csv", None),
    "games_tried":      ("full_games_tried.csv", None),
    "games":            ("full_games.csv", ["appid"]),
    "game_report":      ("full_game_report.csv", ["appid"]),
    "page_logs":        ("full_page_logs.csv", None),
    "review_pool":      ("full_pools.csv", ["review_key", "found_via"]),
    "cleaning_log":     ("cleaning_log.csv", None),
    "reviews":          ("model_data.csv", ["review_key"]),
    "natural_test":     ("natural_test.csv", ["review_key"]),
    "tfidf_vocabulary": ("tfidf_vocabulary.csv", ["term"]),
}

# Extra indexes for common filters
INDEXES = {
    "reviews": [["appid"], ["split"], ["genre"], ["recommended"]],
    "review_pool": [["appid"]],
    "natural_test": [["appid"]],
}


def connect(cfg):
    return sqlite3.connect(cfg.db_path)


def build_database(cfg, tables=TABLES):
    """Write every available CSV to its table, replacing older versions.

    Returns one row per table: rows written, columns, duplicates removed, or
    the reason it was skipped.
    """
    log = []
    with connect(cfg) as con:
        for table, (file, key) in tables.items():
            path = cfg.processed_dir / file
            if not path.exists():
                log.append({"table": table, "source": file, "status": "missing file"})
                continue
            df = pd.read_csv(path, low_memory=False)
            before = len(df)
            if key:
                df = df.drop_duplicates(key)
            con.execute(f'DROP TABLE IF EXISTS "{table}"')
            df.to_sql(table, con, index=False)
            if key:
                cols = ", ".join(f'"{c}"' for c in key)
                con.execute(f'CREATE UNIQUE INDEX "ux_{table}" ON "{table}" ({cols})')
            for i, cols in enumerate(INDEXES.get(table, [])):
                if all(c in df.columns for c in cols):
                    con.execute(f'CREATE INDEX "ix_{table}_{i}" ON "{table}" ({", ".join(cols)})')
            log.append({"table": table, "source": file, "status": "ok", "rows": len(df),
                        "columns": df.shape[1], "duplicates removed": before - len(df)})
        _write_run_info(con, cfg)
    return pd.DataFrame(log).convert_dtypes()


def _write_run_info(con, cfg):
    info = pd.DataFrame([{
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": cfg.random_seed,
        "min_words": cfg.min_words,
        "source": cfg.community_base,
    }])
    info.to_sql("run_info", con, index=False, if_exists="replace")


def query(cfg, sql, params=()):
    """Run a SELECT and return a DataFrame."""
    with connect(cfg) as con:
        return pd.read_sql_query(sql, con, params=params)


def tables_overview(cfg):
    """Row and column counts for every table in the database."""
    with connect(cfg) as con:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        rows = []
        for n in names:
            count = con.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0]
            cols = len(con.execute(f'PRAGMA table_info("{n}")').fetchall())
            rows.append({"table": n, "rows": count, "columns": cols})
    return pd.DataFrame(rows)


# Integrity checks: (description, SQL returning a single number, expected value)
CHECKS = [
    ("reviews without a matching game",
     "SELECT COUNT(*) FROM reviews WHERE appid NOT IN (SELECT appid FROM games)", 0),
    ("natural-test reviews without a matching game",
     "SELECT COUNT(*) FROM natural_test WHERE appid NOT IN (SELECT appid FROM games)", 0),
    ("reviews also in the natural test",
     "SELECT COUNT(*) FROM reviews r JOIN natural_test n USING (review_key)", 0),
    ("games in both train and test",
     "SELECT COUNT(*) FROM (SELECT appid FROM reviews GROUP BY appid "
     "HAVING COUNT(DISTINCT split) > 1)", 0),
    ("natural-test games outside the test split",
     "SELECT COUNT(DISTINCT appid) FROM natural_test WHERE appid NOT IN "
     "(SELECT appid FROM reviews WHERE split = 'test')", 0),
    ("reviews with missing label",
     "SELECT COUNT(*) FROM reviews WHERE recommended IS NULL", 0),
    ("reviews with empty token text",
     "SELECT COUNT(*) FROM reviews WHERE text_tokens IS NULL OR TRIM(text_tokens) = ''", 0),
    ("reviews not found in the loaded pool",
     "SELECT COUNT(*) FROM reviews WHERE review_key NOT IN (SELECT review_key FROM review_pool)", 0),
]


def integrity_checks(cfg, checks=CHECKS):
    """Run each check and compare it with the expected value."""
    rows = []
    with connect(cfg) as con:
        for desc, sql, expected in checks:
            try:
                value = con.execute(sql).fetchone()[0]
                rows.append({"check": desc, "value": value, "expected": expected,
                             "pass": value == expected})
            except sqlite3.Error as e:
                rows.append({"check": desc, "value": None, "expected": expected,
                             "pass": False, "error": str(e)})
    return pd.DataFrame(rows)
