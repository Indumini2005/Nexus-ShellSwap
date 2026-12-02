"""Unit tests for planner-tunable safety-rule thresholds."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from shellswap.db import get_connection, init_schema
from shellswap.rules_config import RuleConfig, load_rule_config, save_rule_config
from shellswap.solver import solve_vacancy_chain
from shellswap.validator import validate_single_move


def test_load_rule_config_defaults_when_unset(tmp_path: Path) -> None:
    conn = get_connection(tmp_path / "unset.db")
    init_schema(conn, reset=True)
    try:
        cfg = load_rule_config(conn)
    finally:
        conn.close()
    assert cfg == RuleConfig()


def test_save_and_load_rule_config_round_trip(tmp_path: Path) -> None:
    conn = get_connection(tmp_path / "roundtrip.db")
    init_schema(conn, reset=True)
    try:
        custom = RuleConfig(
            urgent_expiry_days=21,
            perishable_high_rack_expiry_days=45,
            max_chain_depth=3,
            near_weight_limit_ratio=0.80,
        )
        save_rule_config(conn, custom)
        loaded = load_rule_config(conn)
    finally:
        conn.close()
    assert loaded == custom


def _urgent_perishable_sku() -> dict:
    return {
        "sku_id": "SKU-URGENT",
        "weight_kg": 100.0,
        "temp_zone": "ambient",
        "size_class": "M",
        "is_perishable": 1,
        "expiry_days": 20,
    }


def _src_bin() -> dict:
    return {
        "bin_id": "A-01-01-1",
        "aisle": 1,
        "is_blocked": 0,
        "status": "occupied",
        "sku_id": "SKU-URGENT",
        "temp_zone": "ambient",
        "size_class": "L",
        "max_weight_kg": 1200.0,
        "distance_m": 10.0,
        "level": 1,
    }


def _dest_bin() -> dict:
    return {
        "bin_id": "D-38-01-1",
        "aisle": 38,
        "is_blocked": 0,
        "status": "empty",
        "sku_id": None,
        "temp_zone": "ambient",
        "size_class": "L",
        "max_weight_kg": 1200.0,
        "distance_m": 90.0,
        "level": 1,
    }


def test_tighter_urgent_expiry_threshold_rejects_previously_fine_move() -> None:
    sku = _urgent_perishable_sku()
    src = _src_bin()
    dest = _dest_bin()

    # 20 days left, default threshold (14) does not flag this as "urgent".
    default_result = validate_single_move(sku=sku, src_bin=src, dest_bin=dest)
    assert default_result.is_valid

    # Raise the urgent-expiry threshold above 20 -- the same move now violates FEFO.
    strict_cfg = RuleConfig(urgent_expiry_days=25)
    strict_result = validate_single_move(sku=sku, src_bin=src, dest_bin=dest, rule_config=strict_cfg)
    assert not strict_result.is_valid
    assert any("EXPIRY_ORDER_VIOLATION" in v for v in strict_result.violations)


def test_solver_respects_custom_max_chain_depth(tmp_path: Path) -> None:
    conn = get_connection(tmp_path / "depth.db")
    init_schema(conn, reset=True)
    try:
        skus = pd.DataFrame(
            [
                {"sku_id": f"SKU-{i}", "stock_code": f"C{i}", "description": f"Item {i}", "weight_kg": 100.0, "temp_zone": "ambient", "size_class": "M", "is_perishable": 0, "expiry_days": None}
                for i in range(5)
            ]
        )
        bins = pd.DataFrame(
            [
                {"bin_id": "A-01-01-1", "zone": "A", "aisle": 1, "rack": 1, "level": 1, "distance_m": 10.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-0"},
                {"bin_id": "B-06-01-1", "zone": "B", "aisle": 6, "rack": 1, "level": 1, "distance_m": 40.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-1"},
                {"bin_id": "C-20-01-1", "zone": "C", "aisle": 20, "rack": 1, "level": 1, "distance_m": 60.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-2"},
                {"bin_id": "D-38-01-1", "zone": "D", "aisle": 38, "rack": 1, "level": 1, "distance_m": 90.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-3"},
                {"bin_id": "D-45-01-1", "zone": "D", "aisle": 45, "rack": 1, "level": 1, "distance_m": 110.0, "max_weight_kg": 1200.0, "temp_zone": "ambient", "size_class": "L", "is_blocked": 0, "status": "empty", "sku_id": None},
            ]
        )
        skus.to_sql("skus", conn, if_exists="append", index=False)
        bins.to_sql("bins", conn, if_exists="append", index=False)
        conn.commit()

        from shellswap.gate import hold_vacancy_bin, load_state_dicts

        hold_vacancy_bin(conn, "D-45-01-1")
        bins_by_id, skus_by_id = load_state_dicts(conn)
        predicted = {f"SKU-{i}": float(10 + i * 10) for i in range(5)}

        tight_cfg = RuleConfig(max_chain_depth=2)
        chain = solve_vacancy_chain(
            "D-45-01-1",
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=predicted,
            move_cost_per_move_m=1.0,
            rule_config=tight_cfg,
            max_moves=tight_cfg.max_chain_depth,
        )
        if chain is not None:
            assert len(chain.moves) <= 2
    finally:
        conn.close()
