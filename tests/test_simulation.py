"""Tests for deterministic 30-day KPI replay and 1,000+ chain rule-safety stress check."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shellswap.db import get_connection
from shellswap.simulation import run_30_day_replay
from shellswap.solver import solve_vacancy_chain
from shellswap.validator import SwapMove, validate_chain
from shellswap.warehouse_gen import initialize_warehouse_db
from tests.test_warehouse_gen import _make_synthetic_demand


def test_30_day_replay_is_deterministic_and_hits_kpi_targets(tmp_path: Path) -> None:
    db_path = tmp_path / "replay.db"
    demand = _make_synthetic_demand(n_skus=4000, n_days=120, seed=42)
    initialize_warehouse_db(
        db_path=db_path,
        mirror_dir=None,
        seed=42,
        catalog_picks=demand,
    )

    conn = get_connection(db_path)
    try:
        rep1 = run_30_day_replay(conn, seed=42)
        rep2 = run_30_day_replay(conn, seed=42)
    finally:
        conn.close()

    # Identical KPI regeneration on same seed (Section 06 gate)
    assert rep1.to_dict() == rep2.to_dict()
    assert rep1.rule_violations == 0
    assert rep1.zone_a_fast_day0_pct >= 53.0
    assert rep1.zone_a_fast_day30_shellswap_pct > 80.0
    assert rep1.day30_travel_reduction_pct > 10.0
    assert rep1.planner_effort_hrs_per_week < 1.5


def test_1000_chains_zero_rule_violations_with_edge_cases(tmp_path: Path) -> None:
    """Section 07 verification: >= 1,000 simulated chains including deliberate edge cases -> 0 violations."""
    db_path = tmp_path / "stress.db"
    demand = _make_synthetic_demand(n_skus=4000, n_days=120, seed=99)
    initialize_warehouse_db(db_path=db_path, mirror_dir=None, seed=99, catalog_picks=demand)

    conn = get_connection(db_path)
    try:
        bins_df = pd.read_sql_query("SELECT * FROM bins", conn)
        skus_df = pd.read_sql_query("SELECT * FROM skus", conn)
    finally:
        conn.close()

    bins_by_id = {r["bin_id"]: dict(r) for r in bins_df.to_dict(orient="records")}
    skus_by_id = {r["sku_id"]: dict(r) for r in skus_df.to_dict(orient="records")}

    # Inject blocked aisles and varied predicted picks
    rng = np.random.default_rng(99)
    blocked_aisles = {3, 19, 41}
    for b in bins_by_id.values():
        if b["aisle"] in blocked_aisles:
            b["is_blocked"] = 1

    preds = {sid: float(rng.pareto(1.2) + 0.1) for sid in skus_by_id}

    # 1. Test 550 deliberate rule-breaking candidate chains: validator must reject ALL 550
    all_bin_ids = list(bins_by_id.keys())
    rejected_invalid = 0
    for i in range(550):
        b1, b2, b3 = rng.choice(all_bin_ids, size=3, replace=False)
        # Deliberately corrupt at least one constraint (e.g. blocked aisle, wrong temp, or overweight)
        bad_sku = f"SKU-{int(rng.integers(1, 4001)):04d}"
        if i % 3 == 0:
            # Force into blocked aisle
            b1 = next(bid for bid, row in bins_by_id.items() if row["aisle"] == 3)
        elif i % 3 == 1:
            # Force mismatched temp
            bad_sku = next(sid for sid, s in skus_by_id.items() if s["temp_zone"] == "frozen")
            b1 = next(bid for bid, row in bins_by_id.items() if row["temp_zone"] == "ambient")
        else:
            # Force overweight onto level 4 (350kg max)
            bad_sku = next(sid for sid, s in skus_by_id.items() if s["weight_kg"] > 800.0)
            b1 = next(bid for bid, row in bins_by_id.items() if row["level"] == 4)

        bad_chain = [
            SwapMove(1, bad_sku, b2, b1, 10.0, float(bins_by_id[b2]["distance_m"]), float(bins_by_id[b1]["distance_m"])),
            SwapMove(2, bad_sku, b3, b2, 10.0, float(bins_by_id[b3]["distance_m"]), float(bins_by_id[b2]["distance_m"])),
        ]
        res = validate_chain(bad_chain, bins_by_id, skus_by_id, blocked_aisles=blocked_aisles)
        if not res.is_valid:
            rejected_invalid += 1
    assert rejected_invalid == 550

    # 2. Test 500 solver-generated vacancy chains across random empty/vacated bins: 0 violations
    empty_bins = [
        bid for bid, row in bins_by_id.items()
        if row["status"] == "empty" and row["aisle"] not in blocked_aisles
    ]
    sample_vacancies = rng.choice(empty_bins, size=min(500, len(empty_bins)), replace=False)
    for vac_id in sample_vacancies:
        chain = solve_vacancy_chain(
            str(vac_id),
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=preds,
            blocked_aisles=blocked_aisles,
        )
        if chain is not None:
            res = validate_chain(
                chain.moves,
                bins_by_id=bins_by_id,
                skus_by_id=skus_by_id,
                vacancy_bin_id=str(vac_id),
                blocked_aisles=blocked_aisles,
            )
            assert res.is_valid, f"Solver emitted invalid chain: {res.violations}"
