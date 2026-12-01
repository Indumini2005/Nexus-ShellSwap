"""Seeded synthetic warehouse generator (5,000 bins, 4,000 SKUs, Day-0 drift)."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from shellswap.data_loader import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    build_demand_panel,
)
from shellswap.db import (
    DEFAULT_DB_PATH,
    DEFAULT_MIRROR_DIR,
    export_csv_mirror,
    get_connection,
    init_schema,
)

SIZE_RANK = {"S": 1, "M": 2, "L": 3}

# 50 aisles x 25 racks x 4 levels = 5,000 bins
N_AISLES = 50
N_RACKS_PER_AISLE = 25
N_LEVELS = 4

LEVEL_MAX_WEIGHT_KG = {
    1: 1200.0,
    2: 900.0,
    3: 600.0,
    4: 350.0,
}


def _aisle_zone(aisle: int) -> str:
    if aisle <= 5:
        return "A"  # 500 bins (10%)
    if aisle <= 15:
        return "B"  # 1,000 bins (20%)
    if aisle <= 30:
        return "C"  # 1,500 bins (30%)
    return "D"  # 2,000 bins (40%)


def _rack_temp_zone(rack: int) -> str:
    if rack <= 21:
        return "ambient"  # 84%
    if rack <= 23:
        return "chilled"  # 8%
    return "frozen"  # 8%


def _rack_size_class(rack: int, level: int) -> str:
    if level == 1 or rack <= 7:
        return "L"
    if rack <= 18:
        return "M"
    return "S"


def generate_bins_df() -> pd.DataFrame:
    """Create the deterministic 5,000-location warehouse floorplan."""
    rows = []
    for aisle in range(1, N_AISLES + 1):
        zone = _aisle_zone(aisle)
        for rack in range(1, N_RACKS_PER_AISLE + 1):
            temp_zone = _rack_temp_zone(rack)
            for level in range(1, N_LEVELS + 1):
                bin_id = f"{zone}-{aisle:02d}-{rack:02d}-{level}"
                # Aisle-by-aisle one-way walking distance from dispatch (metres)
                distance_m = round(
                    6.0 + (aisle - 1) * 2.1 + (rack - 1) * 0.45 + (level - 1) * 0.25,
                    2,
                )
                rows.append(
                    {
                        "bin_id": bin_id,
                        "zone": zone,
                        "aisle": aisle,
                        "rack": rack,
                        "level": level,
                        "distance_m": distance_m,
                        "max_weight_kg": LEVEL_MAX_WEIGHT_KG[level],
                        "temp_zone": temp_zone,
                        "size_class": _rack_size_class(rack, level),
                        "is_blocked": 0,
                        "status": "empty",
                        "sku_id": None,
                    }
                )
    return pd.DataFrame(rows)


def generate_sku_attributes(
    catalog_df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Attach synthetic physical/safety attributes to the 4,000 Online Retail II SKUs."""
    rng = np.random.default_rng(seed)
    n = len(catalog_df)

    temp_zones = rng.choice(
        ["ambient", "chilled", "frozen"],
        size=n,
        p=[0.84, 0.08, 0.08],
    )
    size_classes = rng.choice(
        ["S", "M", "L"],
        size=n,
        p=[0.30, 0.45, 0.25],
    )
    # Weights aligned with palletized distribution (50 kg to 1,150 kg)
    weights = np.round(rng.uniform(50.0, 1150.0, size=n), 1)

    # ~25% perishable SKUs; chilled/frozen are much more likely to be perishable
    perishable_probs = np.where(temp_zones == "ambient", 0.14, 0.85)
    is_perishable = (rng.random(n) < perishable_probs).astype(int)
    expiry_days = np.where(
        is_perishable == 1,
        rng.integers(7, 181, size=n),
        -1,
    )

    skus_df = catalog_df[["sku_id", "stock_code", "description"]].copy()
    skus_df["weight_kg"] = weights
    skus_df["temp_zone"] = temp_zones
    skus_df["size_class"] = size_classes
    skus_df["is_perishable"] = is_perishable
    skus_df["expiry_days"] = [
        int(d) if p == 1 else None for d, p in zip(expiry_days, is_perishable)
    ]
    return skus_df


def _can_fit_bin(sku_row: dict, bin_row: dict) -> bool:
    return (
        bin_row["is_blocked"] == 0
        and sku_row["temp_zone"] == bin_row["temp_zone"]
        and sku_row["weight_kg"] <= bin_row["max_weight_kg"]
        and SIZE_RANK[sku_row["size_class"]] <= SIZE_RANK[bin_row["size_class"]]
    )


def assign_initial_slotting_with_drift(
    bins_df: pd.DataFrame,
    skus_df: pd.DataFrame,
    picks_df: pd.DataFrame,
    history_days: int = 90,
    target_occupied: int = 4400,
    zone_a_fast_share: float = 0.55,
    seed: int = 42,
) -> pd.DataFrame:
    """Populate 4,400 of 5,000 bins with Day-0 slotting drift (~55% fast-movers in Zone A).

    Top-20% velocity SKUs (top 800 by 90-day pick history) are identified.
    Exactly ~55% of Zone A bins (275 of 500) receive fast-mover SKUs, while
    ~225 Zone A bins receive slower SKUs (representing slotting drift).
    Every initial placement strictly satisfies physical safety rules.
    """
    rng = np.random.default_rng(seed)
    bins = bins_df.copy()

    hist = (
        picks_df[picks_df["day_idx"] < history_days]
        .groupby("sku_id")["picks"]
        .sum()
        .reindex(skus_df["sku_id"], fill_value=0)
    )
    ranked_skus = hist.sort_values(ascending=False).index.tolist()
    top_k = max(1, int(round(0.20 * len(ranked_skus))))  # 800 fast movers
    fast_skus = ranked_skus[:top_k]
    slow_skus = ranked_skus[top_k:]

    sku_lookup = skus_df.set_index("sku_id").to_dict(orient="index")
    bin_records = bins.to_dict(orient="records")

    zone_a_indices = [i for i, b in enumerate(bin_records) if b["zone"] == "A"]
    non_a_indices = [i for i, b in enumerate(bin_records) if b["zone"] != "A"]

    rng.shuffle(zone_a_indices)
    rng.shuffle(non_a_indices)

    target_zone_a_fast = int(round(len(zone_a_indices) * zone_a_fast_share))  # 275
    # Keep Zone A nearly full (e.g., 490/500 occupied: 275 fast + 215 slow, 10 empty)
    # or 500/500 occupied so ~225 misplaced slow SKUs exist in Zone A as stated in Section 07.
    zone_a_fast_pool = list(fast_skus)
    zone_a_slow_pool = list(slow_skus)
    rng.shuffle(zone_a_fast_pool)
    rng.shuffle(zone_a_slow_pool)

    assigned_skus: set[str] = set()
    placed_fast_in_a = 0
    placed_slow_in_a = 0

    def place_from_pool(bin_idx: int, pool: list[str], allow_reuse: bool = False) -> bool:
        b = bin_records[bin_idx]
        for pos, sid in enumerate(pool):
            if not allow_reuse and sid in assigned_skus:
                continue
            if _can_fit_bin(sku_lookup[sid], b):
                b["status"] = "occupied"
                b["sku_id"] = sid
                assigned_skus.add(sid)
                pool.pop(pos)
                return True
        return False

    # 1. Fill Zone A: 275 fast movers + remaining 225 slow movers (total 500 in Zone A)
    for b_idx in zone_a_indices:
        if placed_fast_in_a < target_zone_a_fast:
            if place_from_pool(b_idx, zone_a_fast_pool):
                placed_fast_in_a += 1
                continue
        if place_from_pool(b_idx, zone_a_slow_pool):
            placed_slow_in_a += 1

    # 2. Place remaining unplaced SKUs across Zones B, C, D
    remaining_skus = [sid for sid in ranked_skus if sid not in assigned_skus]
    rng.shuffle(remaining_skus)

    open_non_a = list(non_a_indices)
    occupied_count = sum(1 for b in bin_records if b["status"] == "occupied")

    for sid in remaining_skus:
        if occupied_count >= target_occupied:
            break
        s_attr = sku_lookup[sid]
        for list_pos, b_idx in enumerate(open_non_a):
            b = bin_records[b_idx]
            if _can_fit_bin(s_attr, b):
                b["status"] = "occupied"
                b["sku_id"] = sid
                assigned_skus.add(sid)
                open_non_a.pop(list_pos)
                occupied_count += 1
                break

    # 3. Fill remaining slots up to target_occupied (4,400) with reserve pallets of fast/medium SKUs
    reserve_candidates = list(ranked_skus)
    rng.shuffle(reserve_candidates)
    cand_ptr = 0
    while occupied_count < target_occupied and open_non_a and cand_ptr < len(reserve_candidates):
        sid = reserve_candidates[cand_ptr]
        cand_ptr += 1
        s_attr = sku_lookup[sid]
        for list_pos, b_idx in enumerate(open_non_a):
            b = bin_records[b_idx]
            if _can_fit_bin(s_attr, b):
                b["status"] = "occupied"
                b["sku_id"] = sid
                open_non_a.pop(list_pos)
                occupied_count += 1
                break

    return pd.DataFrame(bin_records)


def initialize_warehouse_db(
    db_path: Path = DEFAULT_DB_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    mirror_dir: Path = DEFAULT_MIRROR_DIR,
    seed: int = 42,
    history_days: int = 90,
    replay_days: int = 30,
    catalog_picks: Optional[tuple[pd.DataFrame, pd.DataFrame]] = None,
) -> dict[str, float | int | str]:
    """Build and persist the seeded SQLite warehouse + CSV mirror.

    Returns summary metrics verifying Day-0 state (A1 & A2).
    """
    if catalog_picks is None:
        catalog_df, picks_df = build_demand_panel(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            n_skus=4000,
            history_days=history_days,
            replay_days=replay_days,
            seed=seed,
        )
    else:
        catalog_df, picks_df = catalog_picks

    bins_df = generate_bins_df()
    skus_df = generate_sku_attributes(catalog_df, seed=seed)
    slotted_bins_df = assign_initial_slotting_with_drift(
        bins_df=bins_df,
        skus_df=skus_df,
        picks_df=picks_df,
        history_days=history_days,
        seed=seed,
    )

    conn = get_connection(db_path)
    try:
        init_schema(conn, reset=True)
        skus_df.to_sql("skus", conn, if_exists="append", index=False)
        slotted_bins_df.to_sql("bins", conn, if_exists="append", index=False)
        picks_df.to_sql("pick_history", conn, if_exists="append", index=False)

        meta_rows = [
            ("seed", str(seed)),
            ("history_days", str(history_days)),
            ("replay_days", str(replay_days)),
            ("current_day_idx", str(history_days)),
            ("demand_source", "Online Retail II (Chen, 2012, CC BY 4.0)"),
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO sim_meta (key, value) VALUES (?, ?)",
            meta_rows,
        )
        conn.commit()

        if mirror_dir is not None:
            export_csv_mirror(conn, mirror_dir)

        summary = compute_warehouse_snapshot(conn, history_days=history_days)
    finally:
        conn.close()

    return summary


def compute_warehouse_snapshot(
    conn: sqlite3.Connection,
    history_days: int = 90,
) -> dict[str, float | int]:
    """Compute occupancy and Zone A fast-mover share metrics from SQLite."""
    total_bins = conn.execute("SELECT COUNT(*) FROM bins").fetchone()[0]
    occupied_bins = conn.execute(
        "SELECT COUNT(*) FROM bins WHERE status = 'occupied'"
    ).fetchone()[0]
    zone_a_total = conn.execute(
        "SELECT COUNT(*) FROM bins WHERE zone = 'A'"
    ).fetchone()[0]

    top_fast_rows = conn.execute(
        """
        SELECT sku_id
        FROM pick_history
        WHERE day_idx < ?
        GROUP BY sku_id
        ORDER BY SUM(picks) DESC, sku_id ASC
        LIMIT 800
        """,
        (history_days,),
    ).fetchall()
    fast_set = {r[0] for r in top_fast_rows}

    zone_a_skus = conn.execute(
        "SELECT sku_id FROM bins WHERE zone = 'A' AND status = 'occupied'"
    ).fetchall()
    zone_a_fast_count = sum(1 for r in zone_a_skus if r[0] in fast_set)

    return {
        "total_bins": int(total_bins),
        "occupied_bins": int(occupied_bins),
        "occupancy_pct": round(100.0 * occupied_bins / max(1, total_bins), 2),
        "zone_a_bins": int(zone_a_total),
        "zone_a_fast_count": int(zone_a_fast_count),
        "zone_a_fast_share_pct": round(
            100.0 * zone_a_fast_count / max(1, zone_a_total), 2
        ),
    }
