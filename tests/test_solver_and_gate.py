"""Unit tests for the bounded vacancy-chain solver and human-gated commit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from shellswap.db import get_connection, init_schema
from shellswap.gate import (
    StaleStateError,
    approve_chain,
    hold_vacancy_bin,
    load_state_dicts,
    reject_chain,
)
from shellswap.solver import solve_vacancy_chain


def _setup_example_db(db_path: Path):
    """Build the proposal Section 03 illustrative warehouse in SQLite."""
    conn = get_connection(db_path)
    init_schema(conn, reset=True)

    skus = pd.DataFrame(
        [
            {"sku_id": "SKU-RAINCOAT", "stock_code": "RC01", "description": "Raincoats", "weight_kg": 150.0, "temp_zone": "ambient", "size_class": "M", "is_perishable": 0, "expiry_days": None},
            {"sku_id": "SKU-HAMPERS", "stock_code": "GH01", "description": "Gift Hampers", "weight_kg": 220.0, "temp_zone": "ambient", "size_class": "M", "is_perishable": 0, "expiry_days": None},
            {"sku_id": "SKU-WATER", "stock_code": "BW01", "description": "Bottled Water", "weight_kg": 400.0, "temp_zone": "ambient", "size_class": "L", "is_perishable": 0, "expiry_days": None},
            {"sku_id": "SKU-FROZEN", "stock_code": "FZ01", "description": "Frozen Goods", "weight_kg": 180.0, "temp_zone": "frozen", "size_class": "M", "is_perishable": 1, "expiry_days": 20},
        ]
    )
    bins = pd.DataFrame(
        [
            {"bin_id": "A-01-01-1", "zone": "A", "aisle": 1, "rack": 1, "level": 1, "distance_m": 10.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-RAINCOAT"},
            {"bin_id": "B-06-01-1", "zone": "B", "aisle": 6, "rack": 1, "level": 1, "distance_m": 40.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-HAMPERS"},
            {"bin_id": "D-38-01-1", "zone": "D", "aisle": 38, "rack": 1, "level": 1, "distance_m": 90.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-WATER"},
            {"bin_id": "D-39-01-1", "zone": "D", "aisle": 39, "rack": 1, "level": 1, "distance_m": 95.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "empty", "sku_id": None},
            {"bin_id": "D-42-01-1", "zone": "D", "aisle": 42, "rack": 1, "level": 1, "distance_m": 105.0, "max_weight_kg": 1200.0, "temp_zone": "frozen", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-FROZEN"},
        ]
    )
    skus.to_sql("skus", conn, if_exists="append", index=False)
    bins.to_sql("bins", conn, if_exists="append", index=False)
    conn.commit()
    return conn


def test_solver_finds_proposal_chain_and_respects_no_chain(tmp_path: Path) -> None:
    conn = _setup_example_db(tmp_path / "example.db")
    try:
        hold_vacancy_bin(conn, "D-39-01-1")
        bins_by_id, skus_by_id = load_state_dicts(conn)
        predicted = {
            "SKU-RAINCOAT": 2.0,
            "SKU-HAMPERS": 80.0,
            "SKU-WATER": 35.0,
            "SKU-FROZEN": 90.0,  # Frozen must NEVER be placed into ambient A-01-01-1
        }
        chain = solve_vacancy_chain(
            "D-39-01-1",
            bins_by_id,
            skus_by_id,
            predicted,
            move_cost_per_move_m=20.0,
        )
        assert chain is not None
        assert 2 <= len(chain.moves) <= 5
        assert chain.validation.is_valid
        assert chain.net_delta_d_m == 3980.0
        assert chain.net_objective_m > 0
        assert all(m.sku_id != "SKU-FROZEN" for m in chain.moves)

        # When move cost exceeds benefit, solver must cleanly return None ("no chain")
        no_chain = solve_vacancy_chain(
            "D-39-01-1",
            bins_by_id,
            skus_by_id,
            predicted,
            move_cost_per_move_m=2500.0,
        )
        assert no_chain is None
    finally:
        conn.close()


def test_human_gate_reject_approve_and_stale_state(tmp_path: Path) -> None:
    db_path = tmp_path / "gate.db"
    conn = _setup_example_db(db_path)
    try:
        hold_vacancy_bin(conn, "D-39-01-1")
        bins_by_id, skus_by_id = load_state_dicts(conn)
        predicted = {"SKU-RAINCOAT": 2.0, "SKU-HAMPERS": 80.0, "SKU-WATER": 35.0, "SKU-FROZEN": 90.0}
        chain = solve_vacancy_chain("D-39-01-1", bins_by_id, skus_by_id, predicted)
        assert chain is not None

        before_map = dict(conn.execute("SELECT bin_id, sku_id FROM bins ORDER BY bin_id").fetchall())

        # Reject must keep all SKU assignments unchanged
        reject_id = reject_chain(conn, chain, approver="Planner A", mirror_dir=None)
        assert reject_id is not None
        after_reject_map = dict(conn.execute("SELECT bin_id, sku_id FROM bins ORDER BY bin_id").fetchall())
        assert before_map == after_reject_map
        assert conn.execute("SELECT status FROM bins WHERE bin_id='D-39-01-1'").fetchone()[0] == "empty"

        # Hold again, approve, and verify atomic update + audit log
        hold_vacancy_bin(conn, "D-39-01-1")
        audit_id = approve_chain(conn, chain, approver="Planner A", mirror_dir=None)
        assert audit_id > 0

        assert conn.execute("SELECT sku_id FROM bins WHERE bin_id='A-01-01-1'").fetchone()[0] == "SKU-HAMPERS"
        assert conn.execute("SELECT sku_id FROM bins WHERE bin_id='D-39-01-1'").fetchone()[0] == "SKU-RAINCOAT"
        assert conn.execute("SELECT sku_id FROM bins WHERE bin_id='B-06-01-1'").fetchone()[0] == "SKU-WATER"
        assert conn.execute("SELECT status FROM bins WHERE bin_id='D-38-01-1'").fetchone()[0] == "empty"

        logs = conn.execute("SELECT action, approver FROM audit_log ORDER BY id").fetchall()
        assert [(r["action"], r["approver"]) for r in logs] == [
            ("REJECT", "Planner A"),
            ("APPROVE", "Planner A"),
        ]

        # Re-approving an already-committed (stale) chain must fail cleanly with StaleStateError
        with pytest.raises(StaleStateError):
            approve_chain(conn, chain, approver="Planner A", mirror_dir=None)
    finally:
        conn.close()
