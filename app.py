"""ShellSwap — Shift Planner Dashboard & Evaluation UI (runs locally via Streamlit)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from shellswap.data_loader import DEFAULT_PROCESSED_DIR
from shellswap.db import DEFAULT_DB_PATH, DEFAULT_MIRROR_DIR, get_connection
from shellswap.forecaster import FastMoverForecaster, build_standing_candidate_queue
from shellswap.gate import (
    StaleStateError,
    approve_chain,
    hold_vacancy_bin,
    load_state_dicts,
    release_held_bin,
    reject_chain,
)
from shellswap.scenarios import (
    run_scenario_1_seasonal_surge,
    run_scenario_2_constraint_safety,
    run_scenario_3_human_gate,
)
from shellswap.simulation import run_30_day_replay
from shellswap.solver import ProposedChain, solve_vacancy_chain
from shellswap.warehouse_gen import compute_warehouse_snapshot, initialize_warehouse_db

st.set_page_config(
    page_title="ShellSwap · Vacancy-Chain Re-slotting",
    page_icon="🐚",
    layout="wide",
)


@st.cache_resource(show_spinner="Training Fast-Mover Demand Model on 90-day pick history...")
def get_trained_forecaster(db_path_str: str, seed: int) -> tuple[FastMoverForecaster, dict[str, float]]:
    conn = get_connection(Path(db_path_str))
    try:
        picks_df = pd.read_sql_query("SELECT * FROM pick_history", conn)
    finally:
        conn.close()
    forecaster = FastMoverForecaster(seed=seed, horizon_days=7)
    comp = forecaster.fit_and_validate(
        picks_df,
        history_days=90,
        save_comparison_path=DEFAULT_PROCESSED_DIR / "model_comparison.json",
    )
    preds = forecaster.predict_sku_velocities(picks_df, cutoff_day=105)
    return forecaster, preds


def ensure_db_ready(db_path: Path, seed: int = 42) -> None:
    if not db_path.exists():
        with st.spinner("Initializing seeded 5,000-bin warehouse from Online Retail II..."):
            initialize_warehouse_db(db_path=db_path, seed=seed)


def main() -> None:
    ensure_db_ready(DEFAULT_DB_PATH, seed=42)

    st.title("🐚 ShellSwap — Vacancy-Chain Re-slotting Agent")
    st.caption(
        "Human-gated, bounded vacancy-chain optimization (k ≤ 5) for space-constrained urban warehouses · "
        "Demand: Online Retail II (Chen 2012, CC BY 4.0) · Layout & safety attributes: seeded synthetic"
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Warehouse Controls")
        seed = st.number_input("Simulation Seed", min_value=1, max_value=9999, value=42, step=1)
        move_cost_m = st.slider(
            "Move-effort cost per move (m/day equiv.)",
            min_value=2.0,
            max_value=40.0,
            value=8.0,
            step=1.0,
        )
        blocked_aisle_input = st.multiselect(
            "Temporarily Blocked Aisles",
            options=list(range(1, 51)),
            default=[],
            help="Simulate aisle closures (maintenance / forklift blockages).",
        )
        blocked_aisles = set(blocked_aisle_input)

        if st.button("Reset to Seeded Day-0 Warehouse", use_container_width=True):
            with st.spinner("Resetting SQLite warehouse and CSV mirror..."):
                initialize_warehouse_db(db_path=DEFAULT_DB_PATH, seed=int(seed))
                st.session_state.pop("active_chain", None)
                st.session_state.pop("active_vacancy", None)
                st.cache_resource.clear()
            st.success("Warehouse reset to Day-0 baseline (~55% Zone A fast-mover share).")
            st.rerun()

        st.divider()
        st.markdown(
            "**Safety Guarantees**\n"
            "- Hard rules run in deterministic Python, never ML\n"
            "- Zero inventory writes without Planner Approval\n"
            "- Live bin states re-verified at approval time"
        )

    forecaster, predicted_picks = get_trained_forecaster(str(DEFAULT_DB_PATH), int(seed))

    conn = get_connection(DEFAULT_DB_PATH)
    try:
        snapshot = compute_warehouse_snapshot(conn, history_days=90)
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    finally:
        conn.close()

    # Top KPI strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Storage Locations", f"{snapshot['total_bins']:,}", f"{snapshot['occupied_bins']:,} occupied ({snapshot['occupancy_pct']}%)")
    c2.metric("Zone A Fast-Mover Share", f"{snapshot['zone_a_fast_share_pct']}%", f"{snapshot['zone_a_fast_count']} / {snapshot['zone_a_bins']} bins")
    c3.metric("Model Top-800 Recall", f"{forecaster.comparison.gbr_top800_recall * 100:.1f}%" if forecaster.comparison else "N/A", "vs. MA baseline")
    c4.metric("Audit Log Decisions", f"{audit_count}", "Human-gated commits")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Shift Planner Desk",
            "2. 30-Day KPI Replay",
            "3. Reviewer Scenarios",
            "4. Floorplan & Audit Log",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: SHIFT PLANNER DESK
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Vacancy Trigger & Human Approval Gate")
        conn = get_connection(DEFAULT_DB_PATH)
        try:
            bins_df = pd.read_sql_query("SELECT * FROM bins", conn)
            skus_df = pd.read_sql_query("SELECT * FROM skus", conn)
        finally:
            conn.close()

        queue_df = build_standing_candidate_queue(bins_df, predicted_picks, top_n=15)

        left_col, right_col = st.columns([1.1, 1.9])
        with left_col:
            st.markdown("**Trigger a Bin Vacancy**")
            candidate_vac_bins = bins_df[
                (bins_df["status"].isin(["occupied", "empty", "held"]))
                & (bins_df["is_blocked"] == 0)
                & (~bins_df["aisle"].isin(blocked_aisles))
            ].sort_values(["zone", "distance_m"], ascending=[False, False])

            default_list = candidate_vac_bins["bin_id"].head(200).tolist()
            selected_bin = st.selectbox(
                "Select bin to vacate / plan from",
                options=default_list,
                index=0,
                help="Simulates a bin emptying after dispatch and places a temporary 'held' lock.",
            )

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("Hold & Propose Chain", type="primary", use_container_width=True):
                    conn = get_connection(DEFAULT_DB_PATH)
                    try:
                        # Release previous hold if user switches bins without deciding
                        prev_vac = st.session_state.get("active_vacancy")
                        if prev_vac and prev_vac != selected_bin:
                            release_held_bin(conn, prev_vac)

                        hold_vacancy_bin(conn, selected_bin, force_empty_if_occupied=True)
                        bins_by_id, skus_by_id = load_state_dicts(conn)
                        chain = solve_vacancy_chain(
                            selected_bin,
                            bins_by_id=bins_by_id,
                            skus_by_id=skus_by_id,
                            predicted_picks=predicted_picks,
                            move_cost_per_move_m=float(move_cost_m),
                            blocked_aisles=blocked_aisles,
                        )
                        st.session_state["active_vacancy"] = selected_bin
                        st.session_state["active_chain"] = chain
                    finally:
                        conn.close()
                    st.rerun()

            with col_btn2:
                if st.button("Clear Hold", use_container_width=True):
                    prev_vac = st.session_state.pop("active_vacancy", None)
                    st.session_state.pop("active_chain", None)
                    if prev_vac:
                        conn = get_connection(DEFAULT_DB_PATH)
                        try:
                            release_held_bin(conn, prev_vac)
                        finally:
                            conn.close()
                    st.rerun()

            st.markdown("**Standing Candidate Queue (Top Misplaced SKUs)**")
            st.dataframe(
                queue_df[["bin_id", "sku_id", "zone", "distance_m", "pred_picks", "potential_saving"]].head(8),
                use_container_width=True,
                hide_index=True,
            )

        with right_col:
            active_vac = st.session_state.get("active_vacancy")
            active_chain: ProposedChain | None = st.session_state.get("active_chain")

            if active_vac is None:
                st.info("Select a bin on the left and click **Hold & Propose Chain** to generate a rule-checked vacancy chain.")
            elif active_chain is None:
                st.warning(
                    f"Vacancy held at **{active_vac}**, but solver returned **No Chain**: "
                    "no 2–5 move cascade yields positive travel savings above move-effort cost while satisfying all safety rules."
                )
            else:
                st.success(f"Proposed {len(active_chain.moves)}-Move Vacancy Chain for **{active_vac}** (0 Rule Violations)")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Net Travel Saved", f"{active_chain.net_delta_d_m:+.1f} m/day")
                m2.metric("Move-Effort Cost", f"{active_chain.move_cost_m:.1f} m/day")
                m3.metric("Net Objective", f"{active_chain.net_objective_m:+.1f} m/day")
                m4.metric("Est. Window", f"{active_chain.estimated_exec_minutes:.0f} min")

                st.markdown(f"**Plain-language summary:** {active_chain.plain_summary}")

                sku_desc_map = dict(zip(skus_df["sku_id"], skus_df["description"]))
                chain_rows = [
                    {
                        "Step": mv.step,
                        "SKU": mv.sku_id,
                        "Description": str(sku_desc_map.get(mv.sku_id, ""))[:32],
                        "From": mv.from_bin,
                        "To": mv.to_bin,
                        "d_old (m)": mv.d_old_m,
                        "d_new (m)": mv.d_new_m,
                        "Pred Picks/day": round(mv.expected_picks, 2),
                        "Benefit (m/day)": mv.benefit_m_per_day,
                    }
                    for mv in active_chain.moves
                ]
                st.dataframe(pd.DataFrame(chain_rows), use_container_width=True, hide_index=True)

                if active_chain.validation.warnings:
                    st.warning("Advisory Warnings: " + " | ".join(active_chain.validation.warnings))

                approver_name = st.text_input("Planner Name / ID", value="Shift Planner")
                gate_c1, gate_c2 = st.columns(2)
                with gate_c1:
                    if st.button("✅ Approve & Commit Chain", type="primary", use_container_width=True):
                        conn = get_connection(DEFAULT_DB_PATH)
                        try:
                            audit_id = approve_chain(
                                conn,
                                active_chain,
                                approver=approver_name,
                                blocked_aisles=blocked_aisles,
                                mirror_dir=DEFAULT_MIRROR_DIR,
                            )
                            st.session_state.pop("active_chain", None)
                            st.session_state.pop("active_vacancy", None)
                            st.success(f"Chain committed atomically! Audit Log ID #{audit_id} recorded.")
                        except StaleStateError as exc:
                            st.error(str(exc))
                        finally:
                            conn.close()
                        st.rerun()

                with gate_c2:
                    if st.button("❌ Reject (No Inventory Change)", use_container_width=True):
                        conn = get_connection(DEFAULT_DB_PATH)
                        try:
                            audit_id = reject_chain(
                                conn,
                                active_chain,
                                approver=approver_name,
                                mirror_dir=DEFAULT_MIRROR_DIR,
                            )
                            st.session_state.pop("active_chain", None)
                            st.session_state.pop("active_vacancy", None)
                            st.info(f"Rejected. Database bin assignments unchanged (Audit Log ID #{audit_id}).")
                        finally:
                            conn.close()
                        st.rerun()

    # ------------------------------------------------------------------
    # TAB 2: 30-DAY KPI REPLAY
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("30-Day Replay: ShellSwap vs. No-ShellSwap Control")
        replay_cache = DEFAULT_PROCESSED_DIR / "replay_report.json"

        if st.button("Run Fresh 30-Day Seeded Replay", type="primary"):
            with st.spinner("Running deterministic 30-day replay on 5,000 bins (same seed)..."):
                conn = get_connection(DEFAULT_DB_PATH)
                try:
                    rep = run_30_day_replay(
                        conn,
                        seed=int(seed),
                        move_cost_per_move_m=float(move_cost_m),
                        save_report_path=replay_cache,
                    )
                    report_dict = rep.to_dict()
                finally:
                    conn.close()
            st.success("30-day replay completed and saved.")
        elif replay_cache.exists():
            report_dict = json.loads(replay_cache.read_text(encoding="utf-8"))
        else:
            report_dict = None

        if report_dict is None:
            st.info("Click **Run Fresh 30-Day Seeded Replay** above to generate KPI benchmarks.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Zone A Fast-Mover Share (Day 30)",
                f"{report_dict['zone_a_fast_day30_shellswap_pct']}%",
                f"from {report_dict['zone_a_fast_day0_pct']}% (Target >80%)",
            )
            k2.metric(
                "Pick Travel Reduction (Day 30)",
                f"{report_dict['day30_travel_reduction_pct']}%",
                f"{report_dict['cumulative_travel_reduction_pct']}% cumulative (Target >10%)",
            )
            k3.metric(
                "Planner Review Effort",
                f"{report_dict['planner_effort_hrs_per_week']} hrs/wk",
                "vs 4.0 hrs/wk baseline (Target <1.5)",
            )
            k4.metric(
                "Rule Violations",
                f"{report_dict['rule_violations']}",
                f"{report_dict['total_chains_proposed']} chains validated (Target 0)",
            )

            series_df = pd.DataFrame(report_dict["daily_series"])
            ch1, ch2 = st.columns(2)
            with ch1:
                st.markdown("**Zone A Fast-Mover Share (%)**")
                st.line_chart(
                    series_df.set_index("day_idx")[
                        ["shellswap_zone_a_fast_pct", "control_zone_a_fast_pct"]
                    ].rename(
                        columns={
                            "shellswap_zone_a_fast_pct": "ShellSwap (%)",
                            "control_zone_a_fast_pct": "Control (%)",
                        }
                    )
                )
            with ch2:
                st.markdown("**Daily Demand-Weighted Pick Travel (m)**")
                st.line_chart(
                    series_df.set_index("day_idx")[
                        ["shellswap_travel_m", "control_travel_m"]
                    ].rename(
                        columns={
                            "shellswap_travel_m": "ShellSwap (m)",
                            "control_travel_m": "Control (m)",
                        }
                    )
                )

            st.markdown("**Fast-Mover Model vs. 14-Day Moving Average Baseline (Honest Evaluation)**")
            mc = report_dict["model_comparison"]
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": "Gradient Boosted Regressor (scikit-learn)",
                            "MAE": mc["gbr_mae"],
                            "RMSE": mc["gbr_rmse"],
                            "Top-800 Fast-Mover Recall": f"{mc['gbr_top800_recall'] * 100:.2f}%",
                        },
                        {
                            "Model": "14-Day Moving Average Baseline",
                            "MAE": mc["ma_mae"],
                            "RMSE": mc["ma_rmse"],
                            "Top-800 Fast-Mover Recall": f"{mc['ma_top800_recall'] * 100:.2f}%",
                        },
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 3: 3 REVIEWER SCENARIOS
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Repeatable Competition Scenarios (Proposal Section 06)")
        if st.button("Run All 3 Reviewer Scenarios", type="primary"):
            with st.spinner("Running Scenarios 1, 2, and 3 on isolated DB clones..."):
                s1 = run_scenario_1_seasonal_surge(DEFAULT_DB_PATH)
                s2 = run_scenario_2_constraint_safety(DEFAULT_DB_PATH)
                s3 = run_scenario_3_human_gate(DEFAULT_DB_PATH)
                st.session_state["scenario_results"] = (s1, s2, s3)

        res_tuple = st.session_state.get("scenario_results")
        if res_tuple:
            s1, s2, s3 = res_tuple
            with st.expander(f"✅ {s1['scenario']} — {s1['chain_length']} moves, {s1['net_delta_d_m']:+.1f} m/day saved", expanded=True):
                st.write(s1["plain_summary"])
                st.dataframe(pd.DataFrame(s1["moves"]), use_container_width=True, hide_index=True)

            with st.expander(f"✅ {s2['scenario']} — Blocked Aisle {s2['blocked_aisle']} & Frozen SKU {s2['injected_frozen_sku']} respected", expanded=True):
                st.write("Direct unsafe temperature test rejected:", s2["unsafe_temp_rejected"])
                st.write("Direct blocked aisle test rejected:", s2["unsafe_aisle_rejected"])
                st.write("Solver result:", s2["plain_summary"])
                if s2["moves"]:
                    st.dataframe(pd.DataFrame(s2["moves"]), use_container_width=True, hide_index=True)

            with st.expander("✅ " + s3["scenario"] + " — Reject preserves DB; Approve commits & logs", expanded=True):
                st.write(
                    f"DB unchanged after Reject: `{s3['db_unchanged_after_reject']}` | "
                    f"DB updated after Approve: `{s3['db_updated_after_approve']}`"
                )
                st.dataframe(pd.DataFrame(s3["audit_entries"]), use_container_width=True, hide_index=True)
        else:
            st.info("Click **Run All 3 Reviewer Scenarios** to verify Seasonal Surge, Constraint Safety, and Human Gate end-to-end.")

    # ------------------------------------------------------------------
    # TAB 4: FLOORPLAN & AUDIT LOG
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Warehouse Zone Summary & Audit Trail")
        conn = get_connection(DEFAULT_DB_PATH)
        try:
            zone_df = pd.read_sql_query(
                """
                SELECT zone,
                       COUNT(*) AS total_bins,
                       SUM(CASE WHEN status = 'occupied' THEN 1 ELSE 0 END) AS occupied,
                       SUM(CASE WHEN status = 'empty' THEN 1 ELSE 0 END) AS empty,
                       SUM(CASE WHEN status = 'held' THEN 1 ELSE 0 END) AS held,
                       SUM(is_blocked) AS blocked,
                       ROUND(AVG(distance_m), 1) AS avg_distance_m
                FROM bins
                GROUP BY zone
                ORDER BY zone
                """,
                conn,
            )
            audit_df = pd.read_sql_query("SELECT * FROM audit_log ORDER BY id DESC", conn)
        finally:
            conn.close()

        st.dataframe(zone_df, use_container_width=True, hide_index=True)
        st.markdown("**Audit Log (`audit_log` SQLite table + CSV mirror)**")
        if audit_df.empty:
            st.caption("No Approve/Reject decisions committed yet. Use Tab 1 to approve or reject a chain.")
        else:
            st.dataframe(audit_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
