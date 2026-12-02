"""One-command setup, verification, and replay bootstrap for ShellSwap."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from shellswap.data_loader import DEFAULT_PROCESSED_DIR, build_demand_panel
from shellswap.db import DEFAULT_DB_PATH, get_connection
from shellswap.scenarios import (
    run_scenario_1_seasonal_surge,
    run_scenario_2_constraint_safety,
    run_scenario_3_human_gate,
    run_scenario_4_no_chain_needed,
)
from shellswap.simulation import run_30_day_replay
from shellswap.warehouse_gen import initialize_warehouse_db


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize ShellSwap warehouse DB, run 30-day KPI replay & 4 scenarios."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--launch-ui",
        action="store_true",
        help="Launch the Streamlit Planner Dashboard after verification.",
    )
    args = parser.parse_args()

    print("[1/4] Preparing Online Retail II demand panel...")
    cat_df, picks_df = build_demand_panel(seed=args.seed)
    print(f"      Loaded {len(cat_df)} SKUs across {picks_df['day_idx'].nunique()} days.")

    print("[2/4] Initializing seeded 5,000-bin SQLite warehouse + CSV mirror...")
    summary = initialize_warehouse_db(
        db_path=DEFAULT_DB_PATH,
        seed=args.seed,
        catalog_picks=(cat_df, picks_df),
    )
    print(f"      Day-0 snapshot: {summary}")

    print("[3/4] Running 30-day ShellSwap vs. Control replay...")
    conn = get_connection(DEFAULT_DB_PATH)
    try:
        report = run_30_day_replay(
            conn,
            seed=args.seed,
            save_report_path=DEFAULT_PROCESSED_DIR / "replay_report.json",
        )
    finally:
        conn.close()
    kpi_summary = {k: v for k, v in report.to_dict().items() if k != "daily_series"}
    print("      30-day KPI report:", json.dumps(kpi_summary, indent=2))

    print("[4/4] Running all 4 competition reviewer scenarios...")
    s1 = run_scenario_1_seasonal_surge(DEFAULT_DB_PATH)
    s2 = run_scenario_2_constraint_safety(DEFAULT_DB_PATH)
    s3 = run_scenario_3_human_gate(DEFAULT_DB_PATH)
    s4 = run_scenario_4_no_chain_needed(DEFAULT_DB_PATH)
    print(
        f"      Scenario 1: {s1['passed']} ({s1['chain_length']} moves, {s1['net_delta_d_m']:+.1f} m/day) | "
        f"Scenario 2: {s2['passed']} | Scenario 3: {s3['passed']} | Scenario 4: {s4['passed']}"
    )

    if args.launch_ui:
        print("Launching Streamlit Planner Dashboard...")
        print(
            "Tip: to also demo the POS/Inventory trigger, run "
            "'streamlit run pos_app.py --server.port 8502' in a second terminal -- "
            "it shares this same warehouse database."
        )
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(ROOT_DIR / "app.py")],
            check=True,
        )


if __name__ == "__main__":
    main()
