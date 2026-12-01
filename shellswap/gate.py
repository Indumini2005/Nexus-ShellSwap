"""Transactional human-approval gate and audit logger for ShellSwap."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from shellswap.db import DEFAULT_MIRROR_DIR, export_csv_mirror
from shellswap.solver import ProposedChain
from shellswap.validator import validate_chain


class StaleStateError(RuntimeError):
    """Raised when live SQLite bin state changed or fails validation at approval time."""


def load_state_dicts(
    conn: sqlite3.Connection,
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Read current bins and skus tables into lookup dictionaries."""
    bins_df = pd.read_sql_query("SELECT * FROM bins", conn)
    skus_df = pd.read_sql_query("SELECT * FROM skus", conn)
    bins_by_id = {
        row["bin_id"]: row for row in bins_df.to_dict(orient="records")
    }
    skus_by_id = {
        row["sku_id"]: row for row in skus_df.to_dict(orient="records")
    }
    return bins_by_id, skus_by_id


def hold_vacancy_bin(
    conn: sqlite3.Connection,
    bin_id: str,
    *,
    force_empty_if_occupied: bool = False,
) -> dict:
    """Flag an emptied bin as 'held' so inbound putaway cannot claim it mid-planning."""
    row = conn.execute("SELECT * FROM bins WHERE bin_id = ?", (bin_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown bin_id: {bin_id}")
    if int(row["is_blocked"]) == 1:
        raise ValueError(f"Bin {bin_id} is blocked and cannot trigger planning.")
    if row["status"] == "occupied" and not force_empty_if_occupied:
        raise ValueError(f"Bin {bin_id} is currently occupied by {row['sku_id']}.")

    conn.execute(
        "UPDATE bins SET status = 'held', sku_id = NULL WHERE bin_id = ?",
        (bin_id,),
    )
    conn.commit()
    updated = conn.execute("SELECT * FROM bins WHERE bin_id = ?", (bin_id,)).fetchone()
    return dict(updated)


def release_held_bin(conn: sqlite3.Connection, bin_id: str) -> None:
    """Return a 'held' bin to 'empty' status without altering any SKU assignments."""
    conn.execute(
        "UPDATE bins SET status = 'empty', sku_id = NULL WHERE bin_id = ? AND status = 'held'",
        (bin_id,),
    )
    conn.commit()


def approve_chain(
    conn: sqlite3.Connection,
    chain: ProposedChain,
    *,
    approver: str = "Shift Planner",
    notes: str = "",
    blocked_aisles: set[int] | None = None,
    mirror_dir: Optional[Path] = DEFAULT_MIRROR_DIR,
) -> int:
    """Re-verify live bin states, commit the entire swap chain atomically, and write audit_log.

    Returns the inserted audit_log row id.
    """
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute("BEGIN IMMEDIATE;")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        live_val = validate_chain(
            chain.moves,
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            vacancy_bin_id=chain.vacancy_bin_id,
            blocked_aisles=blocked_aisles,
        )
        if not live_val.is_valid:
            raise StaleStateError(
                "Approval blocked — live warehouse state failed re-verification: "
                + "; ".join(live_val.violations)
            )

        for move in chain.moves:
            conn.execute(
                "UPDATE bins SET status = 'occupied', sku_id = ? WHERE bin_id = ?",
                (move.sku_id, move.to_bin),
            )
            conn.execute(
                "UPDATE bins SET status = 'empty', sku_id = NULL WHERE bin_id = ?",
                (move.from_bin,),
            )

        cur = conn.execute(
            """
            INSERT INTO audit_log (
                timestamp, action, approver, vacancy_bin_id,
                chain_json, net_delta_d_m, move_cost_m, notes
            ) VALUES (?, 'APPROVE', ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                approver,
                chain.vacancy_bin_id,
                chain.to_chain_json(),
                chain.net_delta_d_m,
                chain.move_cost_m,
                notes,
            ),
        )
        conn.commit()
        audit_id = int(cur.lastrowid)
    except Exception:
        conn.rollback()
        raise

    if mirror_dir is not None:
        export_csv_mirror(conn, mirror_dir)

    return audit_id


def reject_chain(
    conn: sqlite3.Connection,
    chain: ProposedChain,
    *,
    approver: str = "Shift Planner",
    notes: str = "Rejected by planner",
    record_audit: bool = True,
    release_hold: bool = True,
    mirror_dir: Optional[Path] = DEFAULT_MIRROR_DIR,
) -> Optional[int]:
    """Reject a proposed chain without modifying any SKU-to-bin assignments.

    If release_hold is True, returns the held vacancy bin back to 'empty' (still empty, sku_id=NULL).
    """
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    audit_id: Optional[int] = None

    if release_hold:
        conn.execute(
            "UPDATE bins SET status = 'empty', sku_id = NULL WHERE bin_id = ? AND status = 'held'",
            (chain.vacancy_bin_id,),
        )

    if record_audit:
        cur = conn.execute(
            """
            INSERT INTO audit_log (
                timestamp, action, approver, vacancy_bin_id,
                chain_json, net_delta_d_m, move_cost_m, notes
            ) VALUES (?, 'REJECT', ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                approver,
                chain.vacancy_bin_id,
                chain.to_chain_json(),
                chain.net_delta_d_m,
                chain.move_cost_m,
                notes,
            ),
        )
        audit_id = int(cur.lastrowid)

    conn.commit()
    if mirror_dir is not None and (record_audit or release_hold):
        export_csv_mirror(conn, mirror_dir)

    return audit_id
