"""Unit tests for the FastMoverForecaster and deterministic RuleValidator."""

from __future__ import annotations

import numpy as np
import pandas as pd

from shellswap.forecaster import (
    FastMoverForecaster,
    build_standing_candidate_queue,
)
from shellswap.validator import SwapMove, validate_chain, validate_single_move


def _make_sample_picks(n_skus: int = 1200, n_days: int = 90, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sku_ids = [f"SKU-{i + 1:04d}" for i in range(n_skus)]
    base_rates = rng.pareto(1.4, size=n_skus) + 0.1
    dates = pd.date_range("2011-08-11", periods=n_days, freq="D").strftime("%Y-%m-%d")

    rows = []
    for d_idx, d_str in enumerate(dates):
        # Add upward seasonal ramp in recent weeks for top subset
        ramp = 1.0 + 0.015 * max(0, d_idx - 50)
        counts = rng.poisson(base_rates * ramp)
        for sid, c in zip(sku_ids, counts):
            rows.append({"day_idx": d_idx, "date": d_str, "sku_id": sid, "picks": int(c)})
    return pd.DataFrame(rows)


def test_forecaster_trains_compares_baseline_and_ranks_queue() -> None:
    picks_df = _make_sample_picks()
    forecaster = FastMoverForecaster(seed=42, horizon_days=7)
    comp = forecaster.fit_and_validate(picks_df, history_days=90)

    assert comp.gbr_mae >= 0.0
    assert comp.ma_mae >= 0.0
    assert 0.0 <= comp.gbr_top800_recall <= 1.0
    assert 0.0 <= comp.ma_top800_recall <= 1.0

    preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=89)
    assert len(preds) == 1200
    assert all(v >= 0.0 for v in preds.values())

    bins_df = pd.DataFrame(
        [
            {"bin_id": "A-01-01-1", "zone": "A", "distance_m": 10.0, "status": "occupied", "is_blocked": 0, "sku_id": "SKU-0001"},
            {"bin_id": "D-40-01-1", "zone": "D", "distance_m": 95.0, "status": "occupied", "is_blocked": 0, "sku_id": "SKU-0002"},
            {"bin_id": "C-20-01-1", "zone": "C", "distance_m": 60.0, "status": "occupied", "is_blocked": 0, "sku_id": "SKU-0003"},
        ]
    )
    queue = build_standing_candidate_queue(bins_df, preds, top_n=10)
    assert "A-01-01-1" not in queue["bin_id"].tolist()
    assert set(queue["bin_id"]) == {"D-40-01-1", "C-20-01-1"}


def _sample_warehouse_dicts():
    bins = {
        "D-40-01-1": {
            "bin_id": "D-40-01-1", "zone": "D", "aisle": 40, "rack": 1, "level": 1,
            "distance_m": 95.0, "max_weight_kg": 1200.0, "temp_zone": "ambient",
            "size_class": "L", "is_blocked": 0, "status": "held", "sku_id": None,
        },
        "A-01-01-1": {
            "bin_id": "A-01-01-1", "zone": "A", "aisle": 1, "rack": 1, "level": 1,
            "distance_m": 10.0, "max_weight_kg": 1200.0, "temp_zone": "ambient",
            "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-SLOW",
        },
        "B-08-01-2": {
            "bin_id": "B-08-01-2", "zone": "B", "aisle": 8, "rack": 1, "level": 2,
            "distance_m": 40.0, "max_weight_kg": 900.0, "temp_zone": "ambient",
            "size_class": "M", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-FAST",
        },
        "D-38-01-1": {
            "bin_id": "D-38-01-1", "zone": "D", "aisle": 38, "rack": 1, "level": 1,
            "distance_m": 90.0, "max_weight_kg": 1200.0, "temp_zone": "ambient",
            "size_class": "L", "is_blocked": 0, "status": "occupied", "sku_id": "SKU-MED",
        },
        "A-02-25-4": {
            "bin_id": "A-02-25-4", "zone": "A", "aisle": 2, "rack": 25, "level": 4,
            "distance_m": 20.0, "max_weight_kg": 350.0, "temp_zone": "frozen",
            "size_class": "S", "is_blocked": 0, "status": "empty", "sku_id": None,
        },
        "A-03-01-4": {
            "bin_id": "A-03-01-4", "zone": "A", "aisle": 3, "rack": 1, "level": 4,
            "distance_m": 18.0, "max_weight_kg": 350.0, "temp_zone": "ambient",
            "size_class": "S", "is_blocked": 0, "status": "empty", "sku_id": None,
        },
    }
    skus = {
        "SKU-SLOW": {
            "sku_id": "SKU-SLOW", "weight_kg": 400.0, "temp_zone": "ambient",
            "size_class": "M", "is_perishable": 0, "expiry_days": None,
        },
        "SKU-FAST": {
            "sku_id": "SKU-FAST", "weight_kg": 500.0, "temp_zone": "ambient",
            "size_class": "M", "is_perishable": 0, "expiry_days": None,
        },
        "SKU-MED": {
            "sku_id": "SKU-MED", "weight_kg": 300.0, "temp_zone": "ambient",
            "size_class": "M", "is_perishable": 0, "expiry_days": None,
        },
        "SKU-FROZEN": {
            "sku_id": "SKU-FROZEN", "weight_kg": 200.0, "temp_zone": "frozen",
            "size_class": "S", "is_perishable": 1, "expiry_days": 10,
        },
        "SKU-HEAVY": {
            "sku_id": "SKU-HEAVY", "weight_kg": 1000.0, "temp_zone": "ambient",
            "size_class": "L", "is_perishable": 0, "expiry_days": None,
        },
        "SKU-EXPIRING": {
            "sku_id": "SKU-EXPIRING", "weight_kg": 150.0, "temp_zone": "ambient",
            "size_class": "S", "is_perishable": 1, "expiry_days": 10,
        },
    }
    return bins, skus


def test_validator_rejects_all_unsafe_rule_violations() -> None:
    bins, skus = _sample_warehouse_dicts()

    # 1. Weight exceeded (1000 kg -> 350 kg top rack) + size mismatch (L -> S)
    r_weight = validate_single_move(skus["SKU-HEAVY"], bins["A-01-01-1"] | {"sku_id": "SKU-HEAVY"}, bins["A-03-01-4"])
    assert not r_weight.is_valid
    assert any("WEIGHT_EXCEEDED" in v for v in r_weight.violations)
    assert any("SIZE_MISMATCH" in v for v in r_weight.violations)

    # 2. Temperature mismatch (frozen -> ambient)
    r_temp = validate_single_move(skus["SKU-FROZEN"], bins["A-02-25-4"] | {"status": "occupied", "sku_id": "SKU-FROZEN"}, bins["D-40-01-1"])
    assert not r_temp.is_valid
    assert any("TEMPERATURE_MISMATCH" in v for v in r_temp.violations)

    # 3. Blocked aisle
    r_blocked = validate_single_move(
        skus["SKU-FAST"], bins["B-08-01-2"], bins["D-40-01-1"], blocked_aisles={40}
    )
    assert not r_blocked.is_valid
    assert any("BLOCKED_AISLE" in v for v in r_blocked.violations)

    # 4. Expiry rules: urgent perishable demoted farther from dispatch + placed on level 4
    r_exp_demote = validate_single_move(
        skus["SKU-EXPIRING"],
        bins["A-01-01-1"] | {"sku_id": "SKU-EXPIRING"},
        bins["D-40-01-1"],
    )
    assert not r_exp_demote.is_valid
    assert any("EXPIRY_ORDER_VIOLATION" in v for v in r_exp_demote.violations)

    r_exp_high = validate_single_move(
        skus["SKU-EXPIRING"],
        bins["D-40-01-1"] | {"status": "occupied", "sku_id": "SKU-EXPIRING"},
        bins["A-03-01-4"],
    )
    assert not r_exp_high.is_valid
    assert any("EXPIRY_HIGH_RACK" in v for v in r_exp_high.violations)


def test_validator_accepts_valid_3_move_vacancy_chain() -> None:
    bins, skus = _sample_warehouse_dicts()
    moves = [
        SwapMove(step=1, sku_id="SKU-SLOW", from_bin="A-01-01-1", to_bin="D-40-01-1", expected_picks=2.0, d_old_m=10.0, d_new_m=95.0),
        SwapMove(step=2, sku_id="SKU-FAST", from_bin="B-08-01-2", to_bin="A-01-01-1", expected_picks=80.0, d_old_m=40.0, d_new_m=10.0),
        SwapMove(step=3, sku_id="SKU-MED", from_bin="D-38-01-1", to_bin="B-08-01-2", expected_picks=35.0, d_old_m=90.0, d_new_m=40.0),
    ]
    res = validate_chain(moves, bins, skus, vacancy_bin_id="D-40-01-1")
    assert res.is_valid
    assert res.violations == []
    assert sum(m.benefit_m_per_day for m in moves) == 3980.0
