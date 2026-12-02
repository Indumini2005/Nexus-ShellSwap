"""Unit tests for the 'Relocate Item to Another Bin' manual-relocation feature.

Distinct from the vacancy-chain solver/gate (which simulates a dispatch/sale and
discards the triggering bin's occupant): relocation never discards an item, only
ever finds it a new already-EMPTY bin, and never cascades through occupied bins.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from shellswap.db import get_connection, init_schema
from shellswap.gate import approve_relocation, load_state_dicts, reject_relocation
from shellswap.solver import fast_mover_sku_set, find_relocation_target


def _setup_relocation_db(db_path: Path):
    conn = get_connection(db_path)
    init_schema(conn, reset=True)

    skus = pd.DataFrame(
        [
            {"sku_id": "SKU-SLOW", "stock_code": "SL01", "description": "Slow mover", "weight_kg": 100.0, "temp_zone": "ambient", "size_class": "M", "is_perishable": 0, "expiry_days": None},
            {"sku_id": "SKU-FAST", "stock_code": "FA01", "description": "Fast mover", "weight_kg": 100.0, "temp_zone": "ambient", "size_class": "M", "is_perishable": 0, "expiry_days": None},
            {"sku_id": "SKU-FAST2", "stock_code": "FA02", "description": "Fast mover near dispatch", "weight_kg": 100.0, "temp_zone": "ambient", "size_class": "M", "is_perishable": 0, "expiry_days": None},
            {"sku_id": "SKU-FROZEN", "stock_code": "FZ01", "description": "Frozen item", "weight_kg": 100.0, "temp_zone": "frozen", "size_class": "M", "is_perishable": 1, "expiry_days": 60},
        ]
    )
    bins = pd.DataFrame(
        [
            {"bin_id": "A-00-01-1", "zone": "A", "aisle": 1, "rack": 1, "level": 1, "distance_m": 1.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-FAST2"},
            {"bin_id": "A-01-01-1", "zone": "A", "aisle": 1, "rack": 2, "level": 1, "distance_m": 10.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-SLOW"},
            {"bin_id": "A-02-01-1", "zone": "A", "aisle": 1, "rack": 3, "level": 1, "distance_m": 15.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-FAST"},
            {"bin_id": "A-03-01-1", "zone": "A", "aisle": 1, "rack": 4, "level": 1, "distance_m": 12.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "empty", "sku_id": None},
            {"bin_id": "B-06-01-1", "zone": "B", "aisle": 6, "rack": 1, "level": 1, "distance_m": 40.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "empty", "sku_id": None},
            {"bin_id": "D-99-01-1", "zone": "D", "aisle": 49, "rack": 1, "level": 1, "distance_m": 500.0, "max_weight_kg": 1200.0, "temp_zone": "frozen", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-FROZEN"},
        ]
    )
    skus.to_sql("skus", conn, if_exists="append", index=False)
    bins.to_sql("bins", conn, if_exists="append", index=False)
    conn.commit()
    return conn


FAST_MOVERS = {"SKU-FAST", "SKU-FAST2"}


def test_slow_mover_relocates_to_nearest_valid_empty_bin(tmp_path: Path) -> None:
    conn = _setup_relocation_db(tmp_path / "reloc.db")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        proposal = find_relocation_target(
            "SKU-SLOW",
            "A-01-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks={},
            fast_mover_skus=FAST_MOVERS,
        )
        assert proposal is not None
        assert proposal.to_bin == "A-03-01-1"
        assert proposal.is_fast_mover is False
        assert proposal.is_demotion is False  # slow movers are never flagged as a demotion
        assert proposal.validation.is_valid
    finally:
        conn.close()


def test_fast_mover_prefers_non_demoting_destination(tmp_path: Path) -> None:
    conn = _setup_relocation_db(tmp_path / "reloc.db")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        proposal = find_relocation_target(
            "SKU-FAST",
            "A-02-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks={},
            fast_mover_skus=FAST_MOVERS,
        )
        assert proposal is not None
        assert proposal.to_bin == "A-03-01-1"  # 12m <= source's 15m: not a demotion
        assert proposal.is_fast_mover is True
        assert proposal.is_demotion is False
    finally:
        conn.close()


def test_fast_mover_demotion_flagged_when_no_better_option(tmp_path: Path) -> None:
    conn = _setup_relocation_db(tmp_path / "reloc.db")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        proposal = find_relocation_target(
            "SKU-FAST2",
            "A-00-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks={},
            fast_mover_skus=FAST_MOVERS,
        )
        assert proposal is not None
        # Nearest empty bin is A-03-01-1 (12m), still farther than A-00-01-1's 1m.
        assert proposal.to_bin == "A-03-01-1"
        assert proposal.is_fast_mover is True
        assert proposal.is_demotion is True
    finally:
        conn.close()


def test_no_valid_destination_returns_none(tmp_path: Path) -> None:
    conn = _setup_relocation_db(tmp_path / "reloc.db")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        proposal = find_relocation_target(
            "SKU-FROZEN",
            "D-99-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks={},
            fast_mover_skus=FAST_MOVERS,
        )
        assert proposal is None  # no empty frozen-zone bin exists
    finally:
        conn.close()


def test_fast_mover_sku_set_picks_top_share_by_predicted_picks() -> None:
    predicted = {f"SKU-{i}": float(i) for i in range(10)}  # SKU-9 highest
    fast = fast_mover_sku_set(predicted, share=0.2)
    assert fast == {"SKU-9", "SKU-8"}


def test_approve_relocation_commits_move_and_logs_audit(tmp_path: Path) -> None:
    conn = _setup_relocation_db(tmp_path / "reloc.db")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        proposal = find_relocation_target(
            "SKU-SLOW",
            "A-01-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks={},
            fast_mover_skus=FAST_MOVERS,
        )
        assert proposal is not None
        audit_id = approve_relocation(conn, proposal, approver="Tester", mirror_dir=None)
        assert audit_id > 0

        row_from = conn.execute("SELECT status, sku_id FROM bins WHERE bin_id = ?", ("A-01-01-1",)).fetchone()
        row_to = conn.execute("SELECT status, sku_id FROM bins WHERE bin_id = ?", ("A-03-01-1",)).fetchone()
        assert row_from["status"] == "empty" and row_from["sku_id"] is None
        assert row_to["status"] == "occupied" and row_to["sku_id"] == "SKU-SLOW"

        audit_row = conn.execute("SELECT action, vacancy_bin_id, notes FROM audit_log WHERE id = ?", (audit_id,)).fetchone()
        assert audit_row["action"] == "APPROVE"
        assert audit_row["vacancy_bin_id"] == "A-01-01-1"
        assert "relocation" in audit_row["notes"].lower()
    finally:
        conn.close()


def test_reject_relocation_leaves_bins_unchanged_but_logs(tmp_path: Path) -> None:
    conn = _setup_relocation_db(tmp_path / "reloc.db")
    try:
        bins_by_id, skus_by_id = load_state_dicts(conn)
        proposal = find_relocation_target(
            "SKU-SLOW",
            "A-01-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks={},
            fast_mover_skus=FAST_MOVERS,
        )
        assert proposal is not None
        audit_id = reject_relocation(conn, proposal, approver="Tester", mirror_dir=None)

        row_from = conn.execute("SELECT status, sku_id FROM bins WHERE bin_id = ?", ("A-01-01-1",)).fetchone()
        row_to = conn.execute("SELECT status, sku_id FROM bins WHERE bin_id = ?", ("A-03-01-1",)).fetchone()
        assert row_from["status"] == "occupied" and row_from["sku_id"] == "SKU-SLOW"
        assert row_to["status"] == "empty" and row_to["sku_id"] is None

        audit_row = conn.execute("SELECT action FROM audit_log WHERE id = ?", (audit_id,)).fetchone()
        assert audit_row["action"] == "REJECT"
    finally:
        conn.close()
