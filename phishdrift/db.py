"""SQLite saugykla. Vienas rašantis procesas (rinkėjas), WAL režimas."""
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS urls (
    id         INTEGER PRIMARY KEY,
    url        TEXT NOT NULL,          -- normalizuotas URL
    source     TEXT NOT NULL,          -- openphish | urlhaus | tranco
    label      INTEGER NOT NULL,       -- 1 = kenkėjiškas, 0 = legitimus (domenas)
    first_seen TEXT NOT NULL,          -- UTC ISO, nustato sistema (R1)
    last_seen  TEXT NOT NULL,
    seen_count INTEGER NOT NULL DEFAULT 1,
    list_id    TEXT,                   -- Tranco sąrašo ID (R2)
    added_at   TEXT,                   -- šaltinio pateikta pridėjimo data (URLhaus dateadded), jei yra
    UNIQUE(url, source)
);
CREATE INDEX IF NOT EXISTS idx_urls_first_seen ON urls(first_seen);
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    source     TEXT NOT NULL,
    started_at TEXT NOT NULL,
    status     TEXT NOT NULL,          -- ok | error | skipped
    n_fetched  INTEGER DEFAULT 0,
    n_new      INTEGER DEFAULT 0,
    list_id    TEXT,
    error      TEXT
);
"""

def connect(path: str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    cols = [r[1] for r in con.execute("PRAGMA table_info(urls)")]
    if "added_at" not in cols:  # senos DB migracija
        con.execute("ALTER TABLE urls ADD COLUMN added_at TEXT")
        con.commit()
    return con
