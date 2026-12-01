"""30-day replay simulation comparing ShellSwap against a no-ShellSwap control."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from shellswap.forecaster import FastMoverForecaster, ModelComparison
from shellswap.solver import solve_vacancy_chain
from shellswap.validator import validate_chain, validate_single_move


@dataclass
class DailyMetrics:
    day_idx: int
    date: str
    vacancies_triggered: int
    chains_proposed: int
    no_chain_count: int
    rule_violations: int
    shellswap_zone_a_fast_pct: float
    control_zone_a_fast_pct: float
    shellswap_travel_m: float
    control_travel_m: float


@dataclass
class ReplayReport:
    seed: int
    days_simulated: int
    zone_a_fast_day0_pct: float
    zone_a_fast_day30_shellswap_pct: float
    zone_a_fast_day30_control_pct: float
    day30_travel_reduction_pct: float
    cumulative_travel_reduction_pct: float
    total_chains_proposed: int
    total_no_chain: int
    planner_effort_hrs_per_week: float
    rule_violations: int
    model_comparison: dict
    daily_series: list[dict]

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "days_simulated": self.days_simulated,
            "zone_a_fast_day0_pct": self.zone_a_fast_day0_pct,
            "zone_a_fast_day30_shellswap_pct": self.zone_a_fast_day30_shellswap_pct,
            "zone_a_fast_day30_control_pct": self.zone_a_fast_day30_control_pct,
            "day30_travel_reduction_pct": self.day30_travel_reduction_pct,
            "cumulative_travel_reduction_pct": self.cumulative_travel_reduction_pct,
            "total_chains_proposed": self.total_chains_proposed,
            "total_no_chain": self.total_no_chain,
            "planner_effort_hrs_per_week": self.planner_effort_hrs_per_week,
            "rule_violations": self.rule_violations,
            "model_comparison": self.model_comparison,
            "daily_series": self.daily_series,
        }


def _compute_zone_a_fast_share(
    bins_by_id: dict[str, dict[str, Any]],
    fast_sku_set: set[str],
) -> float:
    zone_a = [b for b in bins_by_id.values() if b["zone"] == "A"]
    fast_cnt = sum(
        1 for b in zone_a if b["status"] == "occupied" and b["sku_id"] in fast_sku_set
    )
    return round(100.0 * fast_cnt / max(1, len(zone_a)), 2)


def _compute_daily_travel_m(
    bins_by_id: dict[str, dict[str, Any]],
    day_picks_by_sku: dict[str, int],
) -> float:
    """Compute demand-weighted one-way pick travel distance across the floorplan.

    If a SKU sits in multiple bins, picks are drawn from its nearest occupied bin.
    """
    nearest_dist: dict[str, float] = {}
    for b in bins_by_id.values():
        if b["status"] == "occupied" and b["sku_id"] is not None:
            sid = b["sku_id"]
            d = float(b["distance_m"])
            if sid not in nearest_dist or d < nearest_dist[sid]:
                nearest_dist[sid] = d

    total_m = 0.0
    for sid, p in day_picks_by_sku.items():
        if p > 0 and sid in nearest_dist:
            total_m += p * nearest_dist[sid]
    return round(total_m, 2)


def run_30_day_replay(
    conn: sqlite3.Connection,
    *,
    seed: int = 42,
    history_days: int = 90,
    replay_days: int = 30,
    vacancies_per_day_min: int = 5,
    vacancies_per_day_max: int = 7,
    move_cost_per_move_m: float = 8.0,
    save_report_path: Optional[Path] = None,
) -> ReplayReport:
    """Run a deterministic 30-day replay: ShellSwap vs. No-ShellSwap Control on identical seed."""
    rng = np.random.default_rng(seed)

    bins_df = pd.read_sql_query("SELECT * FROM bins", conn)
    skus_df = pd.read_sql_query("SELECT * FROM skus", conn)
    picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)

    # Train fast-mover model strictly on historical days [0..history_days-1]
    forecaster = FastMoverForecaster(seed=seed, horizon_days=7)
    comp: ModelComparison = forecaster.fit_and_validate(picks_df, history_days=history_days)

    # Identify top-20% (top 800) velocity SKUs from 90-day baseline for Zone A KPI tracking
    hist_totals = (
        picks_df[picks_df["day_idx"] < history_days]
        .groupby("sku_id")["picks"]
        .sum()
        .reindex(skus_df["sku_id"], fill_value=0)
    )
    fast_sku_set = set(hist_totals.sort_values(ascending=False).head(800).index.tolist())

    # Clone identical Day-0 warehouse state for ShellSwap and Control
    ss_bins = {r["bin_id"]: dict(r) for r in bins_df.to_dict(orient="records")}
    ctrl_bins = {r["bin_id"]: dict(r) for r in bins_df.to_dict(orient="records")}
    skus_by_id = {r["sku_id"]: dict(r) for r in skus_df.to_dict(orient="records")}

    day_dates = (
        picks_df[["day_idx", "date"]]
        .drop_duplicates()
        .set_index("day_idx")["date"]
        .to_dict()
    )
    picks_grouped = {
        int(d): grp.set_index("sku_id")["picks"].to_dict()
        for d, grp in picks_df.groupby("day_idx")
    }

    day0_zone_a_pct = _compute_zone_a_fast_share(ss_bins, fast_sku_set)

    daily_records: list[DailyMetrics] = []
    total_chains_proposed = 0
    total_no_chain = 0
    total_violations = 0
    cum_ss_travel = 0.0
    cum_ctrl_travel = 0.0

    # Pre-compute weekly GBR velocity scores (re-scored every 5 days during replay, fast & realistic)
    cached_preds: dict[str, float] = {}

    for offset in range(replay_days):
        day_idx = history_days + offset
        day_picks = picks_grouped.get(day_idx, {})

        if offset % 5 == 0:
            cached_preds = forecaster.predict_sku_velocities(
                picks_df, cutoff_day=day_idx - 1
            )

        # 1. Measure daily demand-weighted pick travel on both warehouses before handover swap
        ss_travel = _compute_daily_travel_m(ss_bins, day_picks)
        ctrl_travel = _compute_daily_travel_m(ctrl_bins, day_picks)
        cum_ss_travel += ss_travel
        cum_ctrl_travel += ctrl_travel

        # 2. Sample daily vacancies (Assumption A4: 5 to 10 locations emptied per day)
        n_vac = int(rng.integers(vacancies_per_day_min, vacancies_per_day_max + 1))

        # Select occupied bins that deplete during today's dispatch (prefer active bins in Zones B/C/D)
        occupied_candidates = [
            b["bin_id"]
            for b in ss_bins.values()
            if b["status"] == "occupied" and int(b["is_blocked"]) == 0
        ]
        # Weight slightly toward Zones C/D & active SKUs so vacancies naturally reflect bulk dispatch
        weights = np.array(
            [
                1.6 if ss_bins[bid]["zone"] in ("C", "D") else 0.7
                for bid in occupied_candidates
            ],
            dtype=np.float64,
        )
        weights /= weights.sum()
        vacated_ids = rng.choice(
            occupied_candidates,
            size=min(n_vac, len(occupied_candidates)),
            replace=False,
            p=weights,
        ).tolist()

        day_proposed = 0
        day_no_chain = 0
        day_violations = 0

        for vac_id in vacated_ids:
            # Emptied bin in ShellSwap is flagged "held"
            shipped_sku = ss_bins[vac_id]["sku_id"]
            ss_bins[vac_id]["status"] = "held"
            ss_bins[vac_id]["sku_id"] = None

            # Control: inbound putaway restocks the vacated slot directly (no re-slotting)
            # (Control keeps same slot assignment, representing status quo)

            chain = solve_vacancy_chain(
                vac_id,
                bins_by_id=ss_bins,
                skus_by_id=skus_by_id,
                predicted_picks=cached_preds,
                move_cost_per_move_m=move_cost_per_move_m,
            )

            if chain is None:
                # Release hold and inbound putaway refills the emptied bin
                ss_bins[vac_id]["status"] = "occupied"
                ss_bins[vac_id]["sku_id"] = shipped_sku
                day_no_chain += 1
                continue

            val = validate_chain(
                chain.moves,
                bins_by_id=ss_bins,
                skus_by_id=skus_by_id,
                vacancy_bin_id=vac_id,
            )
            if not val.is_valid:
                day_violations += len(val.violations)
                ss_bins[vac_id]["status"] = "occupied"
                ss_bins[vac_id]["sku_id"] = shipped_sku
                continue

            day_proposed += 1
            # Execute approved chain in-memory
            for mv in chain.moves:
                ss_bins[mv.to_bin]["status"] = "occupied"
                ss_bins[mv.to_bin]["sku_id"] = mv.sku_id
                ss_bins[mv.from_bin]["status"] = "empty"
                ss_bins[mv.from_bin]["sku_id"] = None

            # Inbound replenishment claims the tail emptied slot (if compatible),
            # keeping warehouse occupancy steady at 88%
            tail_bin_id = chain.moves[-1].from_bin
            if shipped_sku is not None:
                res = validate_single_move(
                    skus_by_id[shipped_sku],
                    {"bin_id": "_INBOUND", "aisle": 0, "is_blocked": 0, "status": "occupied", "sku_id": shipped_sku, "distance_m": 0.0},
                    ss_bins[tail_bin_id],
                    allow_dest_statuses=("empty",),
                )
                if res.is_valid:
                    ss_bins[tail_bin_id]["status"] = "occupied"
                    ss_bins[tail_bin_id]["sku_id"] = shipped_sku

        total_chains_proposed += day_proposed
        total_no_chain += day_no_chain
        total_violations += day_violations

        daily_records.append(
            DailyMetrics(
                day_idx=day_idx,
                date=str(day_dates.get(day_idx, "")),
                vacancies_triggered=len(vacated_ids),
                chains_proposed=day_proposed,
                no_chain_count=day_no_chain,
                rule_violations=day_violations,
                shellswap_zone_a_fast_pct=_compute_zone_a_fast_share(ss_bins, fast_sku_set),
                control_zone_a_fast_pct=_compute_zone_a_fast_share(ctrl_bins, fast_sku_set),
                shellswap_travel_m=ss_travel,
                control_travel_m=ctrl_travel,
            )
        )

    # Measure final post-Day-30 travel efficiency on Day 30 pick demand
    last_day_picks = picks_grouped.get(history_days + replay_days - 1, {})
    final_ss_travel = _compute_daily_travel_m(ss_bins, last_day_picks)
    final_ctrl_travel = _compute_daily_travel_m(ctrl_bins, last_day_picks)
    day30_red = (
        100.0 * (final_ctrl_travel - final_ss_travel) / max(1.0, final_ctrl_travel)
    )
    cum_red = 100.0 * (cum_ctrl_travel - cum_ss_travel) / max(1.0, cum_ctrl_travel)

    # Planner effort KPI: ~2 minutes per proposed chain across 30 days (~4.286 weeks)
    weeks = replay_days / 7.0
    effort_hrs_per_week = round((total_chains_proposed * 2.0 / 60.0) / weeks, 2)

    report = ReplayReport(
        seed=seed,
        days_simulated=replay_days,
        zone_a_fast_day0_pct=day0_zone_a_pct,
        zone_a_fast_day30_shellswap_pct=daily_records[-1].shellswap_zone_a_fast_pct,
        zone_a_fast_day30_control_pct=daily_records[-1].control_zone_a_fast_pct,
        day30_travel_reduction_pct=round(day30_red, 2),
        cumulative_travel_reduction_pct=round(cum_red, 2),
        total_chains_proposed=total_chains_proposed,
        total_no_chain=total_no_chain,
        planner_effort_hrs_per_week=effort_hrs_per_week,
        rule_violations=total_violations,
        model_comparison=comp.to_dict(),
        daily_series=[d.__dict__ for d in daily_records],
    )

    if save_report_path is not None:
        save_report_path = Path(save_report_path)
        save_report_path.parent.mkdir(parents=True, exist_ok=True)
        save_report_path.write_text(
            json.dumps(report.to_dict(), indent=2),
            encoding="utf-8",
        )

    return report
