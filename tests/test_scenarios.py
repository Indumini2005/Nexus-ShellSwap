"""End-to-end tests for the four repeatable competition reviewer scenarios."""

from __future__ import annotations

from pathlib import Path

from shellswap.scenarios import (
    run_scenario_1_seasonal_surge,
    run_scenario_2_constraint_safety,
    run_scenario_3_human_gate,
    run_scenario_4_no_chain_needed,
)
from shellswap.warehouse_gen import initialize_warehouse_db
from tests.test_warehouse_gen import _make_synthetic_demand


def test_all_four_reviewer_scenarios(tmp_path: Path) -> None:
    db_path = tmp_path / "base_warehouse.db"
    demand = _make_synthetic_demand(n_skus=4000, n_days=120, seed=42)
    initialize_warehouse_db(
        db_path=db_path,
        mirror_dir=None,
        seed=42,
        catalog_picks=demand,
    )

    work_dir = tmp_path / "scenarios"
    s1 = run_scenario_1_seasonal_surge(source_db=db_path, work_dir=work_dir)
    assert s1["passed"] is True
    assert 3 <= s1["chain_length"] <= 5
    assert s1["net_delta_d_m"] > s1["move_cost_m"]

    s2 = run_scenario_2_constraint_safety(source_db=db_path, work_dir=work_dir)
    assert s2["passed"] is True
    assert len(s2["unsafe_temp_rejected"]) >= 1
    assert len(s2["unsafe_aisle_rejected"]) >= 1

    s3 = run_scenario_3_human_gate(source_db=db_path, work_dir=work_dir)
    assert s3["passed"] is True
    assert s3["db_unchanged_after_reject"] is True
    assert s3["db_updated_after_approve"] is True
    assert len(s3["audit_entries"]) == 2

    s4 = run_scenario_4_no_chain_needed(source_db=db_path, work_dir=work_dir)
    assert s4["passed"] is True
    assert s4["chain_proposed"] is False
