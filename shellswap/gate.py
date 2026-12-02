"""Transactional human-approval gate and audit logger for ShellSwap."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

import json

from shellswap.db import DEFAULT_MIRROR_DIR, export_csv_mirror
from shellswap.rules_config import RuleConfig
from shellswap.solver import ProposedChain, RelocationChainProposal, RelocationProposal
from shellswap.validator import validate_chain, validate_single_move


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
    rule_config: RuleConfig | None = None,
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
            rule_config=rule_config,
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


def _relocation_chain_json(proposal: RelocationProposal) -> str:
    return json.dumps(
        [
            {
                "step": 1,
                "sku_id": proposal.sku_id,
                "from_bin": proposal.from_bin,
                "to_bin": proposal.to_bin,
                "expected_picks": round(proposal.expected_picks, 4),
                "d_old_m": proposal.d_old_m,
                "d_new_m": proposal.d_new_m,
                "benefit_m_per_day": proposal.delta_d_m,
            }
        ]
    )


def approve_relocation(
    conn: sqlite3.Connection,
    proposal: RelocationProposal,
    *,
    approver: str = "Shift Planner",
    notes: str = "",
    blocked_aisles: set[int] | None = None,
    rule_config: RuleConfig | None = None,
    mirror_dir: Optional[Path] = DEFAULT_MIRROR_DIR,
) -> int:
    """Re-verify live state and commit a single-move relocation of an OCCUPIED bin's
    current SKU to an empty bin -- unlike approve_chain, this never discards the item.

    Logged to audit_log as an 'APPROVE' action (same table as vacancy chains) with
    notes marking it a manual relocation, so it's distinguishable in the audit trail
    without a schema change.
    """
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute("BEGIN IMMEDIATE;")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        src = bins_by_id.get(proposal.from_bin)
        dst = bins_by_id.get(proposal.to_bin)
        sku = skus_by_id.get(proposal.sku_id)
        if src is None or dst is None or sku is None:
            raise StaleStateError(f"Unknown bin or SKU referenced by relocation of {proposal.sku_id}.")
        live_val = validate_single_move(
            sku=sku,
            src_bin=src,
            dest_bin=dst,
            allow_dest_statuses=("empty",),
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
        )
        if not live_val.is_valid:
            raise StaleStateError(
                "Approval blocked — live warehouse state failed re-verification: "
                + "; ".join(live_val.violations)
            )

        conn.execute(
            "UPDATE bins SET status = 'occupied', sku_id = ? WHERE bin_id = ?",
            (proposal.sku_id, proposal.to_bin),
        )
        conn.execute(
            "UPDATE bins SET status = 'empty', sku_id = NULL WHERE bin_id = ?",
            (proposal.from_bin,),
        )

        full_notes = "Manual relocation (planner-initiated, not a vacancy chain)."
        if notes:
            full_notes += " " + notes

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
                proposal.from_bin,
                _relocation_chain_json(proposal),
                proposal.delta_d_m,
                0.0,
                full_notes,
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


def reject_relocation(
    conn: sqlite3.Connection,
    proposal: RelocationProposal,
    *,
    approver: str = "Shift Planner",
    notes: str = "Rejected by planner",
    mirror_dir: Optional[Path] = DEFAULT_MIRROR_DIR,
) -> int:
    """Log a rejected relocation proposal without touching any bin assignment."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
            proposal.from_bin,
            _relocation_chain_json(proposal),
            proposal.delta_d_m,
            0.0,
            "Manual relocation rejected. " + notes,
        ),
    )
    audit_id = int(cur.lastrowid)
    conn.commit()
    if mirror_dir is not None:
        export_csv_mirror(conn, mirror_dir)
    return audit_id


def _relocation_chain_combined_json(proposal: RelocationChainProposal) -> str:
    moves = []
    if proposal.backfill_chain is not None:
        moves.extend(
            {
                "step": m.step,
                "sku_id": m.sku_id,
                "from_bin": m.from_bin,
                "to_bin": m.to_bin,
                "expected_picks": round(m.expected_picks, 4),
                "d_old_m": m.d_old_m,
                "d_new_m": m.d_new_m,
                "benefit_m_per_day": m.benefit_m_per_day,
            }
            for m in proposal.backfill_chain.moves
        )
    moves.append(
        {
            "step": len(moves) + 1,
            "sku_id": proposal.relocated_sku_id,
            "from_bin": proposal.source_bin,
            "to_bin": proposal.relocated_to_bin,
            "expected_picks": round(proposal.relocated_expected_picks, 4),
            "d_old_m": proposal.relocated_d_old_m,
            "d_new_m": proposal.relocated_d_new_m,
            "benefit_m_per_day": proposal.relocated_delta_d_m,
            "note": "relocated item (not a profitability-driven move)",
        }
    )
    return json.dumps(moves)


def approve_relocation_chain(
    conn: sqlite3.Connection,
    proposal: RelocationChainProposal,
    *,
    approver: str = "Shift Planner",
    notes: str = "",
    blocked_aisles: set[int] | None = None,
    rule_config: RuleConfig | None = None,
    mirror_dir: Optional[Path] = DEFAULT_MIRROR_DIR,
) -> int:
    """Re-verify live state and commit a full relocation proposal: an optional
    profitable backfill chain into the selected bin, plus the selected bin's
    original occupant landing somewhere else -- never discarded.

    Both parts are re-validated against live state inside one atomic transaction,
    exactly like approve_chain, and recorded as a single audit_log 'APPROVE' row.
    """
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute("BEGIN IMMEDIATE;")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)

        live_source = bins_by_id.get(proposal.source_bin)
        if (
            live_source is None
            or live_source["status"] != "occupied"
            or live_source["sku_id"] != proposal.relocated_sku_id
        ):
            raise StaleStateError(
                f"Approval blocked — {proposal.source_bin} no longer holds "
                f"{proposal.relocated_sku_id} as expected (live state changed)."
            )

        if proposal.backfill_chain is not None:
            # Re-create the same premise the proposal was solved under: the source bin
            # pretending to be already vacant, so the backfill cascade's first move
            # (which targets it) re-validates correctly against where this chain
            # actually starts.
            simulated_bins_by_id = dict(bins_by_id)
            simulated_bins_by_id[proposal.source_bin] = {**live_source, "status": "empty", "sku_id": None}
            live_val = validate_chain(
                proposal.backfill_chain.moves,
                bins_by_id=simulated_bins_by_id,
                skus_by_id=skus_by_id,
                vacancy_bin_id=proposal.source_bin,
                blocked_aisles=blocked_aisles,
                rule_config=rule_config,
            )
            if not live_val.is_valid:
                raise StaleStateError(
                    "Approval blocked — live warehouse state failed re-verification: "
                    + "; ".join(live_val.violations)
                )
            for move in proposal.backfill_chain.moves:
                conn.execute(
                    "UPDATE bins SET status = 'occupied', sku_id = ? WHERE bin_id = ?",
                    (move.sku_id, move.to_bin),
                )
                conn.execute(
                    "UPDATE bins SET status = 'empty', sku_id = NULL WHERE bin_id = ?",
                    (move.from_bin,),
                )
        else:
            # No backfill chain: the source bin simply becomes empty before its item
            # is placed elsewhere below.
            conn.execute(
                "UPDATE bins SET status = 'empty', sku_id = NULL WHERE bin_id = ?",
                (proposal.source_bin,),
            )

        src_row = bins_by_id.get(proposal.source_bin)
        landing_row = bins_by_id.get(proposal.relocated_to_bin)
        sku = skus_by_id.get(proposal.relocated_sku_id)
        if src_row is None or landing_row is None or sku is None:
            raise StaleStateError("Unknown bin or SKU referenced by this relocation.")

        # The landing bin may be the backfill chain's own hinge, which the updates
        # above already emptied -- validate against that post-commit state, not the
        # pre-transaction snapshot.
        landing_simulated = dict(landing_row)
        if (
            proposal.backfill_chain is not None
            and proposal.relocated_to_bin == proposal.backfill_chain.moves[-1].from_bin
        ):
            landing_simulated["status"] = "empty"
            landing_simulated["sku_id"] = None

        live_reloc_val = validate_single_move(
            sku=sku,
            src_bin=src_row,
            dest_bin=landing_simulated,
            allow_dest_statuses=("empty",),
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
        )
        if not live_reloc_val.is_valid:
            raise StaleStateError(
                "Approval blocked — relocated item's destination failed live re-verification: "
                + "; ".join(live_reloc_val.violations)
            )
        conn.execute(
            "UPDATE bins SET status = 'occupied', sku_id = ? WHERE bin_id = ?",
            (proposal.relocated_sku_id, proposal.relocated_to_bin),
        )

        full_notes = (
            f"Manual relocation of {proposal.relocated_sku_id} out of {proposal.source_bin} "
            f"to {proposal.relocated_to_bin}"
            + (
                f", with a {len(proposal.backfill_chain.moves)}-move profitable backfill "
                f"chain into {proposal.source_bin}."
                if proposal.backfill_chain is not None
                else " (no profitable backfill chain was found)."
            )
        )
        if notes:
            full_notes += " " + notes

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
                proposal.source_bin,
                _relocation_chain_combined_json(proposal),
                proposal.net_delta_d_m,
                (proposal.backfill_chain.move_cost_m if proposal.backfill_chain is not None else 0.0),
                full_notes,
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


def reject_relocation_chain(
    conn: sqlite3.Connection,
    proposal: RelocationChainProposal,
    *,
    approver: str = "Shift Planner",
    notes: str = "Rejected by planner",
    mirror_dir: Optional[Path] = DEFAULT_MIRROR_DIR,
) -> int:
    """Log a rejected relocation-chain proposal without touching any bin assignment."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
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
            proposal.source_bin,
            _relocation_chain_combined_json(proposal),
            proposal.net_delta_d_m,
            (proposal.backfill_chain.move_cost_m if proposal.backfill_chain is not None else 0.0),
            "Manual relocation rejected. " + notes,
        ),
    )
    audit_id = int(cur.lastrowid)
    conn.commit()
    if mirror_dir is not None:
        export_csv_mirror(conn, mirror_dir)
    return audit_id
