"""SQLite database schema and CSV mirror utilities for ShellSwap."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Union

import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "shellswap.db"
DEFAULT_MIRROR_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "mirror"
TAB5_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "shellswap_tab5.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS skus (
    sku_id TEXT PRIMARY KEY,
    stock_code TEXT NOT NULL,
    description TEXT NOT NULL,
    weight_kg REAL NOT NULL,
    temp_zone TEXT NOT NULL CHECK (temp_zone IN ('ambient', 'chilled', 'frozen')),
    size_class TEXT NOT NULL CHECK (size_class IN ('S', 'M', 'L')),
    is_perishable INTEGER NOT NULL CHECK (is_perishable IN (0, 1)),
    expiry_days INTEGER
);

CREATE TABLE IF NOT EXISTS bins (
    bin_id TEXT PRIMARY KEY,
    zone TEXT NOT NULL CHECK (zone IN ('A', 'B', 'C', 'D')),
    aisle INTEGER NOT NULL,
    rack INTEGER NOT NULL,
    level INTEGER NOT NULL,
    distance_m REAL NOT NULL,
    max_weight_kg REAL NOT NULL,
    temp_zone TEXT NOT NULL CHECK (temp_zone IN ('ambient', 'chilled', 'frozen')),
    size_class TEXT NOT NULL CHECK (size_class IN ('S', 'M', 'L')),
    is_blocked INTEGER NOT NULL DEFAULT 0 CHECK (is_blocked IN (0, 1)),
    status TEXT NOT NULL CHECK (status IN ('occupied', 'empty', 'held')),
    sku_id TEXT,
    FOREIGN KEY (sku_id) REFERENCES skus (sku_id)
);

CREATE INDEX IF NOT EXISTS idx_bins_zone_status ON bins (zone, status);
CREATE INDEX IF NOT EXISTS idx_bins_sku ON bins (sku_id);

CREATE TABLE IF NOT EXISTS pick_history (
    day_idx INTEGER NOT NULL,
    date TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    picks INTEGER NOT NULL,
    PRIMARY KEY (day_idx, sku_id),
    FOREIGN KEY (sku_id) REFERENCES skus (sku_id)
);

CREATE INDEX IF NOT EXISTS idx_picks_sku_day ON pick_history (sku_id, day_idx);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('APPROVE', 'REJECT')),
    approver TEXT NOT NULL,
    vacancy_bin_id TEXT NOT NULL,
    chain_json TEXT NOT NULL,
    net_delta_d_m REAL NOT NULL,
    move_cost_m REAL NOT NULL,
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS sim_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sales_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    bin_id TEXT NOT NULL,
    sku_id TEXT NOT NULL,
    description TEXT NOT NULL,
    sold_by TEXT NOT NULL
);
"""


def get_connection(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row_factory and foreign keys enabled."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(conn: sqlite3.Connection, reset: bool = False) -> None:
    """Initialize SQLite schema; optionally drop existing tables for a clean seeded reset."""
    if reset:
        conn.executescript(
            """
            DROP TABLE IF EXISTS audit_log;
            DROP TABLE IF EXISTS sales_log;
            DROP TABLE IF EXISTS pick_history;
            DROP TABLE IF EXISTS bins;
            DROP TABLE IF EXISTS skus;
            DROP TABLE IF EXISTS sim_meta;
            """
        )
    conn.executescript(SCHEMA_SQL)
    conn.commit()


def export_csv_mirror(
    conn: sqlite3.Connection,
    mirror_dir: Union[str, Path] = DEFAULT_MIRROR_DIR,
) -> dict[str, Path]:
    """Export all core SQLite tables to CSV files for spreadsheet/WMS interoperability."""
    mirror_dir = Path(mirror_dir)
    mirror_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for table in ("skus", "bins", "pick_history", "audit_log", "sales_log"):
        df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
        out_path = mirror_dir / f"{table}.csv"
        df.to_csv(out_path, index=False)
        paths[table] = out_path
    return paths


def import_csv_mirror(
    conn: sqlite3.Connection,
    mirror_dir: Union[str, Path] = DEFAULT_MIRROR_DIR,
) -> None:
    """Load skus, bins, pick_history, and audit_log CSV exports into a fresh SQLite DB."""
    mirror_dir = Path(mirror_dir)
    init_schema(conn, reset=True)
    for table in ("skus", "bins", "pick_history", "audit_log", "sales_log"):
        csv_path = mirror_dir / f"{table}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            if not df.empty:
                df.to_sql(table, conn, if_exists="append", index=False)
    conn.commit()
