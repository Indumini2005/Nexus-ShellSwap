"""Unit tests for SQLite schema, CSV mirror, and Day-0 warehouse generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from shellswap.db import export_csv_mirror, get_connection, import_csv_mirror
from shellswap.warehouse_gen import (
    SIZE_RANK,
    compute_warehouse_snapshot,
    initialize_warehouse_db,
)


def _make_synthetic_demand(n_skus: int = 4000, n_days: int = 120, seed: int = 7):
    rng = np.random.default_rng(seed)
    sku_ids = [f"SKU-{i + 1:04d}" for i in range(n_skus)]
    catalog_df = pd.DataFrame(
        {
            "sku_id": sku_ids,
            "stock_code": [f"SC{i + 1:04d}" for i in range(n_skus)],
            "description": [f"Sample Item {i + 1}" for i in range(n_skus)],
        }
    )
    # Pareto rate per SKU: top 20% generate ~80% of picks
    rates = rng.pareto(1.3, size=n_skus) + 0.05
    rates = np.sort(rates)[::-1]
    dates = pd.date_range("2011-08-11", periods=n_days, freq="D").strftime("%Y-%m-%d")

    rows = []
    for day_idx, d_str in enumerate(dates):
        seasonal_mult = 1.0 + (0.6 if day_idx >= 90 else 0.0)
        day_picks = rng.poisson(rates * seasonal_mult)
        for sku_id, p in zip(sku_ids, day_picks):
            rows.append(
                {
                    "day_idx": day_idx,
                    "date": d_str,
                    "sku_id": sku_id,
                    "picks": int(p),
                }
            )
    picks_df = pd.DataFrame(rows)
    return catalog_df, picks_df


def test_day0_warehouse_assumptions_and_safety(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    mirror_dir = tmp_path / "mirror"
    demand = _make_synthetic_demand()

    summary = initialize_warehouse_db(
        db_path=db_path,
        mirror_dir=mirror_dir,
        seed=42,
        catalog_picks=demand,
    )

    assert summary["total_bins"] == 5000
    assert summary["occupied_bins"] == 4400
    assert summary["occupancy_pct"] == 88.0
    assert summary["zone_a_bins"] == 500
    # Proposal Assumption A2: ~55% of Zone A holds top-20% fast movers at Day 0
    assert 53.0 <= summary["zone_a_fast_share_pct"] <= 57.0

    # Verify every occupied bin satisfies physical rules at Day 0
    conn = get_connection(db_path)
    try:
        joined = pd.read_sql_query(
            """
            SELECT b.bin_id, b.max_weight_kg, b.temp_zone AS bin_temp,
                   b.size_class AS bin_size, b.is_blocked,
                   s.weight_kg, s.temp_zone AS sku_temp, s.size_class AS sku_size
            FROM bins b
            JOIN skus s ON b.sku_id = s.sku_id
            WHERE b.status = 'occupied'
            """,
            conn,
        )
        assert len(joined) == 4400
        assert (joined["is_blocked"] == 0).all()
        assert (joined["bin_temp"] == joined["sku_temp"]).all()
        assert (joined["weight_kg"] <= joined["max_weight_kg"]).all()
        assert (
            joined["sku_size"].map(SIZE_RANK) <= joined["bin_size"].map(SIZE_RANK)
        ).all()

        # Verify CSV mirror round-trip
        export_csv_mirror(conn, mirror_dir)
    finally:
        conn.close()

    reloaded_db = tmp_path / "reloaded.db"
    conn2 = get_connection(reloaded_db)
    try:
        import_csv_mirror(conn2, mirror_dir)
        snap2 = compute_warehouse_snapshot(conn2)
        assert snap2 == summary
    finally:
        conn2.close()
