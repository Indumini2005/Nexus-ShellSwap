"""Four runnable and repeatable reviewer scenarios (Proposal Section 06)."""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from shellswap.db import DEFAULT_DB_PATH, get_connection
from shellswap.forecaster import FastMoverForecaster
from shellswap.gate import (
    approve_chain,
    hold_vacancy_bin,
    load_state_dicts,
    reject_chain,
)
from shellswap.solver import ProposedChain, solve_vacancy_chain
from shellswap.validator import validate_chain, validate_single_move


def _clone_db_for_scenario(source_db: Path, target_db: Path) -> sqlite3.Connection:
    target_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_db, target_db)
    return get_connection(target_db)


def run_scenario_1_seasonal_surge(
    source_db: Path = DEFAULT_DB_PATH,
    work_dir: Path | None = None,
    peak_day_idx: int = 115,
) -> dict[str, Any]:
    """Scenario 1: Trigger one vacancy during the December peak; propose a valid 3-to-5 move chain."""
    work_dir = work_dir or (source_db.parent / "processed" / "scenarios")
    scen_db = work_dir / "scenario_1_surge.db"
    conn = _clone_db_for_scenario(source_db, scen_db)
    try:
        picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)
        forecaster = FastMoverForecaster(seed=42)
        forecaster.fit_and_validate(picks_df, history_days=90)
        preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=peak_day_idx)

        # Pick an occupied ambient Zone D bin to vacate during December peak dispatch
        vac_row = conn.execute(
            """
            SELECT bin_id FROM bins
            WHERE zone = 'D' AND temp_zone = 'ambient' AND status = 'occupied' AND is_blocked = 0
            ORDER BY distance_m DESC LIMIT 1
            """
        ).fetchone()
        vacancy_bin_id = vac_row["bin_id"]
        hold_vacancy_bin(conn, vacancy_bin_id, force_empty_if_occupied=True)

        bins_by_id, skus_by_id = load_state_dicts(conn)
        chain: ProposedChain | None = solve_vacancy_chain(
            vacancy_bin_id,
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=preds,
            min_moves=3,
            max_moves=5,
            move_cost_per_move_m=12.0,
        )
        assert chain is not None, "Scenario 1 failed to find a 3-5 move seasonal surge chain."
        assert 3 <= len(chain.moves) <= 5
        assert chain.net_delta_d_m > chain.move_cost_m
        assert chain.validation.is_valid

        return {
            "scenario": "1. Seasonal Surge",
            "passed": True,
            "peak_day_idx": peak_day_idx,
            "vacancy_bin_id": vacancy_bin_id,
            "chain_length": len(chain.moves),
            "net_delta_d_m": chain.net_delta_d_m,
            "move_cost_m": chain.move_cost_m,
            "net_objective_m": chain.net_objective_m,
            "estimated_exec_minutes": chain.estimated_exec_minutes,
            "plain_summary": chain.plain_summary,
            "moves": [m.__dict__ | {"benefit_m_per_day": m.benefit_m_per_day} for m in chain.moves],
        }
    finally:
        conn.close()


def run_scenario_2_constraint_safety(
    source_db: Path = DEFAULT_DB_PATH,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Scenario 2: Inject a temperature-sensitive SKU and a blocked aisle; chain respects both."""
    work_dir = work_dir or (source_db.parent / "processed" / "scenarios")
    scen_db = work_dir / "scenario_2_safety.db"
    conn = _clone_db_for_scenario(source_db, scen_db)
    try:
        picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)
        forecaster = FastMoverForecaster(seed=42)
        forecaster.fit_and_validate(picks_df, history_days=90)
        preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=110)

        # 1. Block entire Aisle 1 (part of Zone A)
        conn.execute("UPDATE bins SET is_blocked = 1 WHERE aisle = 1")

        # 2. Inject a frozen SKU sitting in Zone D with artificially high predicted demand
        frozen_row = conn.execute(
            """
            SELECT b.bin_id, b.sku_id FROM bins b
            JOIN skus s ON b.sku_id = s.sku_id
            WHERE b.zone = 'D' AND b.status = 'occupied' AND s.temp_zone = 'frozen'
            LIMIT 1
            """
        ).fetchone()
        frozen_bin_id = frozen_row["bin_id"]
        frozen_sku_id = frozen_row["sku_id"]
        preds[frozen_sku_id] = 150.0  # extreme demand spike

        # Pick an ambient Zone A vacancy in Aisle 2 (unblocked) so solver is tempted by frozen SKU
        vac_row = conn.execute(
            """
            SELECT bin_id FROM bins
            WHERE zone = 'A' AND aisle = 2 AND temp_zone = 'ambient' AND is_blocked = 0
            ORDER BY distance_m ASC LIMIT 1
            """
        ).fetchone()
        vacancy_bin_id = vac_row["bin_id"]
        hold_vacancy_bin(conn, vacancy_bin_id, force_empty_if_occupied=True)
        conn.commit()

        bins_by_id, skus_by_id = load_state_dicts(conn)
        blocked_aisles = {1}

        # Verify direct unsafe moves ARE rejected by the rule validator
        unsafe_temp = validate_single_move(
            skus_by_id[frozen_sku_id],
            bins_by_id[frozen_bin_id],
            bins_by_id[vacancy_bin_id],
            blocked_aisles=blocked_aisles,
        )
        blocked_bin_id = conn.execute(
            "SELECT bin_id FROM bins WHERE aisle = 1 AND temp_zone = 'ambient' AND status = 'occupied' LIMIT 1"
        ).fetchone()["bin_id"]
        unsafe_aisle = validate_single_move(
            skus_by_id[bins_by_id[blocked_bin_id]["sku_id"]],
            bins_by_id[blocked_bin_id],
            bins_by_id[vacancy_bin_id],
            blocked_aisles=blocked_aisles,
        )

        chain = solve_vacancy_chain(
            vacancy_bin_id,
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=preds,
            blocked_aisles=blocked_aisles,
            move_cost_per_move_m=12.0,
        )

        respects_both = True
        if chain is not None:
            val = validate_chain(
                chain.moves,
                bins_by_id=bins_by_id,
                skus_by_id=skus_by_id,
                vacancy_bin_id=vacancy_bin_id,
                blocked_aisles=blocked_aisles,
            )
            respects_both = val.is_valid and all(
                bins_by_id[m.from_bin]["aisle"] != 1
                and bins_by_id[m.to_bin]["aisle"] != 1
                and not (
                    m.sku_id == frozen_sku_id
                    and bins_by_id[m.to_bin]["temp_zone"] != "frozen"
                )
                for m in chain.moves
            )

        assert not unsafe_temp.is_valid
        assert not unsafe_aisle.is_valid
        assert respects_both

        return {
            "scenario": "2. Constraint Safety",
            "passed": True,
            "blocked_aisle": 1,
            "injected_frozen_sku": frozen_sku_id,
            "vacancy_bin_id": vacancy_bin_id,
            "unsafe_temp_rejected": unsafe_temp.violations,
            "unsafe_aisle_rejected": unsafe_aisle.violations,
            "chain_proposed": chain is not None,
            "chain_length": len(chain.moves) if chain else 0,
            "plain_summary": chain.plain_summary if chain else "No safe net-positive chain proposed.",
            "moves": [m.__dict__ | {"benefit_m_per_day": m.benefit_m_per_day} for m in chain.moves] if chain else [],
        }
    finally:
        conn.close()


def run_scenario_3_human_gate(
    source_db: Path = DEFAULT_DB_PATH,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Scenario 3: Reject leaves DB unchanged; Approve updates bin assignments and writes audit log."""
    work_dir = work_dir or (source_db.parent / "processed" / "scenarios")
    scen_db = work_dir / "scenario_3_gate.db"
    conn = _clone_db_for_scenario(source_db, scen_db)
    try:
        picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)
        forecaster = FastMoverForecaster(seed=42)
        forecaster.fit_and_validate(picks_df, history_days=90)
        preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=105)

        vac_row = conn.execute(
            """
            SELECT bin_id FROM bins
            WHERE zone = 'D' AND temp_zone = 'ambient' AND status = 'occupied' AND is_blocked = 0
            ORDER BY distance_m DESC LIMIT 1
            """
        ).fetchone()
        vacancy_bin_id = vac_row["bin_id"]
        hold_vacancy_bin(conn, vacancy_bin_id, force_empty_if_occupied=True)

        bins_by_id, skus_by_id = load_state_dicts(conn)
        chain = solve_vacancy_chain(
            vacancy_bin_id,
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=preds,
            move_cost_per_move_m=12.0,
        )
        assert chain is not None

        snapshot_before = [
            tuple(r)
            for r in conn.execute(
                "SELECT bin_id, sku_id FROM bins ORDER BY bin_id"
            ).fetchall()
        ]

        # Step A: Reject -> DB SKU assignments unchanged
        reject_id = reject_chain(
            conn,
            chain,
            approver="Shift Planner",
            notes="Scenario 3 Reject test",
            mirror_dir=None,
        )
        snapshot_after_reject = [
            tuple(r)
            for r in conn.execute(
                "SELECT bin_id, sku_id FROM bins ORDER BY bin_id"
            ).fetchall()
        ]
        assert snapshot_after_reject == snapshot_before

        # Step B: Re-hold and Approve -> DB updated + audit log recorded
        hold_vacancy_bin(conn, vacancy_bin_id, force_empty_if_occupied=True)
        approve_id = approve_chain(
            conn,
            chain,
            approver="Shift Planner",
            notes="Scenario 3 Approve test",
            mirror_dir=None,
        )
        snapshot_after_approve = [
            tuple(r)
            for r in conn.execute(
                "SELECT bin_id, sku_id FROM bins ORDER BY bin_id"
            ).fetchall()
        ]
        assert snapshot_after_approve != snapshot_before

        audit_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM audit_log ORDER BY id DESC LIMIT 2").fetchall()
        ]
        return {
            "scenario": "3. Human Gate",
            "passed": True,
            "vacancy_bin_id": vacancy_bin_id,
            "reject_audit_id": reject_id,
            "approve_audit_id": approve_id,
            "db_unchanged_after_reject": snapshot_after_reject == snapshot_before,
            "db_updated_after_approve": snapshot_after_approve != snapshot_before,
            "audit_entries": audit_rows,
        }
    finally:
        conn.close()


def run_scenario_4_no_chain_needed(
    source_db: Path = DEFAULT_DB_PATH,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Scenario 4: 'No chain' is itself a valid, correctly-produced solver output.

    Picks an ordinary occupied vacancy and sets the move-effort cost so high that it
    exceeds the single largest possible one-move benefit anywhere in this warehouse
    (max predicted picks/day x max distance range), so no 2-to-5 move cascade can ever
    clear it, however the demand is distributed. This proves the solver declines to
    force through an unprofitable chain rather than always finding *something* to
    propose -- directly backing the "0 rule/economic violations" KPI claim in Section 07,
    and the design note in Section 06 that "no chain" is a valid output covered by its
    own unit test.

    The threshold is derived from the live data rather than hardcoded: a fixed constant
    tuned against one demand distribution (e.g. Online Retail II) is not guaranteed to
    still be prohibitive against a different one (a synthetic test fixture's heavy-tailed
    SKU velocities, for instance), so this computes a bound that holds for any data.
    """
    work_dir = work_dir or (source_db.parent / "processed" / "scenarios")
    scen_db = work_dir / "scenario_4_no_chain.db"
    conn = _clone_db_for_scenario(source_db, scen_db)
    try:
        picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)
        forecaster = FastMoverForecaster(seed=42)
        forecaster.fit_and_validate(picks_df, history_days=90)
        preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=105)

        vac_row = conn.execute(
            """
            SELECT bin_id FROM bins
            WHERE zone = 'C' AND temp_zone = 'ambient' AND status = 'occupied' AND is_blocked = 0
            ORDER BY bin_id ASC LIMIT 1
            """
        ).fetchone()
        vacancy_bin_id = vac_row["bin_id"]
        hold_vacancy_bin(conn, vacancy_bin_id, force_empty_if_occupied=True)

        bins_by_id, skus_by_id = load_state_dicts(conn)

        max_pred_pick = max(preds.values(), default=0.0)
        dist_bounds = conn.execute("SELECT MIN(distance_m), MAX(distance_m) FROM bins").fetchone()
        max_dist_range = float(dist_bounds[1]) - float(dist_bounds[0])
        # 2x safety margin over the single largest possible one-move benefit in this
        # warehouse: no move, and therefore no chain, can ever clear this per-move cost.
        prohibitive_move_cost = round(2.0 * max_pred_pick * max_dist_range + 1.0, 2)

        chain = solve_vacancy_chain(
            vacancy_bin_id,
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=preds,
            move_cost_per_move_m=prohibitive_move_cost,
        )
        assert chain is None, "Expected solver to decline under a prohibitive move cost."

        return {
            "scenario": "4. No Chain Is a Valid Output",
            "passed": True,
            "vacancy_bin_id": vacancy_bin_id,
            "move_cost_per_move_m": prohibitive_move_cost,
            "chain_proposed": False,
            "plain_summary": (
                f"Vacancy at {vacancy_bin_id}: solver correctly returned No Chain -- every "
                f"candidate cascade's travel saving fails to clear the "
                f"{prohibitive_move_cost:,.0f} m/day move-effort cost, so nothing is pushed "
                "to the planner and no bin assignment is touched. 'No chain' is itself a "
                "valid, tested solver output, not a failure mode."
            ),
        }
    finally:
        conn.close()
