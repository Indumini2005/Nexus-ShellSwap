"""ShellSwap — Shift Planner Dashboard & Evaluation UI (runs locally via Streamlit)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from shellswap.data_loader import DEFAULT_PROCESSED_DIR
from shellswap.day_scenarios import SCENARIOS, pick_deterministic_vacancy_bin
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


def _fetch_bin_rows(db_path: Path, bin_ids: list[str]) -> list[dict]:
    """Raw, live SELECT straight from the SQLite file -- used to PROVE to a reviewer that
    bins are physically written on Approve, not merely reflected in the UI state."""
    if not bin_ids:
        return []
    conn = get_connection(db_path)
    try:
        placeholders = ",".join("?" for _ in bin_ids)
        rows = conn.execute(
            f"SELECT bin_id, zone, status, sku_id FROM bins WHERE bin_id IN ({placeholders}) ORDER BY bin_id",
            list(bin_ids),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def _db_file_stamp(db_path: Path) -> str:
    """The SQLite file's own last-modified time, read fresh from disk every call."""
    mtime = os.path.getmtime(db_path)
    return datetime.fromtimestamp(mtime).strftime("%H:%M:%S.%f")[:-3]


def _render_db_proof_panel(key_prefix: str = "") -> None:
    """Shows the last Approve/Reject's raw bins-table rows, before vs. after, read live
    from the .db file on disk -- so a reviewer sees the SQLite write happen, not a mock."""
    proof_key = f"{key_prefix}_db_proof" if key_prefix else "db_proof"
    proof = st.session_state.get(proof_key)
    if not proof:
        return
    action = proof["action"]
    icon = "✅" if action == "APPROVE" else "ℹ️"
    with st.expander(
        f"{icon} Live SQLite proof -- `{proof['db_path']}` raw `bins` rows "
        f"({'written' if action == 'APPROVE' else 'left untouched'} by audit #{proof['audit_id']})",
        expanded=True,
    ):
        before_df = pd.DataFrame(proof["before"]).rename(
            columns={"status": "status (before)", "sku_id": "sku_id (before)"}
        )
        after_df = pd.DataFrame(proof["after"]).rename(
            columns={"status": "status (after)", "sku_id": "sku_id (after)"}
        )
        merged = before_df.merge(after_df, on=["bin_id", "zone"])
        merged["changed"] = (
            (merged["status (before)"] != merged["status (after)"])
            | (merged["sku_id (before)"] != merged["sku_id (after)"])
        ).map({True: "✅ CHANGED", False: "— unchanged"})
        st.dataframe(merged, use_container_width=True, hide_index=True)
        st.caption(
            f"File modified-time read straight off disk: **{proof['stamp_before']}** (before decision) "
            f"-> **{proof['stamp_after']}** (after). Query this yourself: "
            f"`SELECT bin_id, status, sku_id FROM bins WHERE bin_id IN "
            f"({', '.join(repr(b) for b in proof['bin_ids'])})` against `{proof['db_path']}`."
        )
        if st.button("Dismiss proof panel", key=f"{key_prefix}_dismiss_db_proof" if key_prefix else "dismiss_db_proof"):
            st.session_state.pop(proof_key, None)
            st.rerun()


def _render_vacancy_review(
    db_path: Path,
    skus_df: pd.DataFrame,
    predicted_picks: dict[str, float],
    move_cost_m: float,
    blocked_aisles: set[int],
    key_prefix: str = "",
    mirror_dir: Path | None = DEFAULT_MIRROR_DIR,
) -> None:
    """Renders the proposed-chain review + Approve/Reject/Suggest-Another gate for
    whichever vacancy is currently held under `key_prefix`. Shared by Tab 1 (manual bin
    selection) and Tab 5 (scripted auto-detected vacancies) so the actual approval logic
    is identical in both places -- only how the vacancy got triggered differs."""

    def k(name: str) -> str:
        return f"{key_prefix}_{name}" if key_prefix else name

    active_vac = st.session_state.get(k("active_vacancy"))
    active_chain: ProposedChain | None = st.session_state.get(k("active_chain"))

    if active_vac is None:
        return
    if active_chain is None:
        st.warning(
            f"Vacancy held at **{active_vac}**, but solver returned **No Chain**: "
            "no 2–5 move cascade yields positive travel savings above move-effort cost while satisfying all safety rules."
        )
        return

    alt_count = st.session_state.get(k("alt_count"), 1)
    alt_label = f" -- alternative #{alt_count}" if alt_count > 1 else ""
    st.success(
        f"Proposed {len(active_chain.moves)}-Move Vacancy Chain for **{active_vac}** "
        f"(0 Rule Violations){alt_label}"
    )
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

    approver_name = st.text_input("Planner Name / ID", value="Shift Planner", key=k("approver_name_input"))
    gate_c1, gate_c2, gate_c3 = st.columns(3)
    with gate_c1:
        if st.button("✅ Approve & Commit Chain", type="primary", use_container_width=True, key=k("approve_btn")):
            conn = get_connection(db_path)
            try:
                audit_id = approve_chain(
                    conn,
                    active_chain,
                    approver=approver_name,
                    blocked_aisles=blocked_aisles,
                    mirror_dir=mirror_dir,
                )
                affected = st.session_state.get(k("pending_proof_bin_ids"), [])
                st.session_state[k("db_proof")] = {
                    "action": "APPROVE",
                    "audit_id": audit_id,
                    "bin_ids": affected,
                    "before": st.session_state.get(k("pending_proof_before"), []),
                    "after": _fetch_bin_rows(db_path, affected),
                    "stamp_before": st.session_state.get(k("pending_proof_stamp_before"), ""),
                    "stamp_after": _db_file_stamp(db_path),
                    "db_path": str(db_path),
                }
                st.session_state.pop(k("active_chain"), None)
                st.session_state.pop(k("active_vacancy"), None)
                st.session_state[k("last_decision")] = ("APPROVE", audit_id, active_vac, len(active_chain.moves))
                st.success(f"Chain committed atomically! Audit Log ID #{audit_id} recorded.")
            except StaleStateError as exc:
                st.error(str(exc))
            finally:
                conn.close()
            st.rerun()

    with gate_c2:
        if st.button("❌ Reject (No Inventory Change)", use_container_width=True, key=k("reject_btn")):
            conn = get_connection(db_path)
            try:
                audit_id = reject_chain(
                    conn,
                    active_chain,
                    approver=approver_name,
                    mirror_dir=mirror_dir,
                )
                affected = st.session_state.get(k("pending_proof_bin_ids"), [])
                st.session_state[k("db_proof")] = {
                    "action": "REJECT",
                    "audit_id": audit_id,
                    "bin_ids": affected,
                    "before": st.session_state.get(k("pending_proof_before"), []),
                    "after": _fetch_bin_rows(db_path, affected),
                    "stamp_before": st.session_state.get(k("pending_proof_stamp_before"), ""),
                    "stamp_after": _db_file_stamp(db_path),
                    "db_path": str(db_path),
                }
                st.session_state.pop(k("active_chain"), None)
                st.session_state.pop(k("active_vacancy"), None)
                st.session_state[k("last_decision")] = ("REJECT", audit_id, active_vac, len(active_chain.moves))
                st.info(f"Rejected. Database bin assignments unchanged (Audit Log ID #{audit_id}).")
            finally:
                conn.close()
            st.rerun()

    with gate_c3:
        if st.button(
            "🔄 Suggest Another Set of Moves",
            use_container_width=True,
            key=k("suggest_alt_btn"),
            help="Keeps this bin held and re-solves, permanently excluding the "
                 "source bins just proposed -- so the next chain is genuinely different, "
                 "not a re-run of the same answer.",
        ):
            conn = get_connection(db_path)
            try:
                excluded = set(st.session_state.get(k("excluded_bins"), set())) | {
                    m.from_bin for m in active_chain.moves
                }
                bins_by_id, skus_by_id = load_state_dicts(conn)
                alt_chain = solve_vacancy_chain(
                    active_vac,
                    bins_by_id=bins_by_id,
                    skus_by_id=skus_by_id,
                    predicted_picks=predicted_picks,
                    move_cost_per_move_m=float(move_cost_m),
                    blocked_aisles=blocked_aisles,
                    excluded_bins=excluded,
                )
                if alt_chain is not None:
                    st.session_state[k("excluded_bins")] = excluded
                    st.session_state[k("alt_count")] = st.session_state.get(k("alt_count"), 1) + 1
                    st.session_state[k("active_chain")] = alt_chain
                    st.session_state.pop(k("db_proof"), None)
                    affected = sorted(
                        {active_vac}
                        | {m.to_bin for m in alt_chain.moves}
                        | {m.from_bin for m in alt_chain.moves}
                    )
                    st.session_state[k("pending_proof_bin_ids")] = affected
                    st.session_state[k("pending_proof_before")] = _fetch_bin_rows(db_path, affected)
                    st.session_state[k("pending_proof_stamp_before")] = _db_file_stamp(db_path)
                else:
                    # Keep the last valid chain on screen; just flag that nothing
                    # further exists once those source bins are taken off the table.
                    st.session_state[k("no_more_alternatives")] = True
            finally:
                conn.close()
            st.rerun()

    if st.session_state.pop(k("no_more_alternatives"), False):
        st.warning(
            "No further distinct, rule-safe, net-positive chain exists for this vacancy "
            "once the previously suggested source bins are excluded. The chain shown above "
            "is the last one found -- Approve it, Reject it, or pick a different bin."
        )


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

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Shift Planner Desk",
            "2. 30-Day KPI Replay",
            "3. Reviewer Scenarios",
            "4. Floorplan & Audit Log",
            "5. Live Shift Playback",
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
            ]
            # Up to 50 bins per zone (farthest-from-dispatch first within each zone) so all
            # 4 zones are actually reachable from the dropdown -- the old single sort+head(200)
            # put only Zone D bins in the list, since sorting by zone then taking the top 200
            # never got past "D" alphabetically.
            default_list = (
                candidate_vac_bins.sort_values("distance_m", ascending=False)
                .groupby("zone", group_keys=False)
                .head(50)["bin_id"]
                .tolist()
            )
            dropdown_bin = st.selectbox(
                "Select bin to vacate / plan from (any SKU -- fast or slow mover; not filtered by velocity)",
                options=default_list,
                index=0,
                help="Simulates a bin emptying after dispatch and places a temporary 'held' lock. "
                     "Shows up to 50 bins per zone so A/B/C/D are all reachable here.",
            )
            manual_bin_input = st.text_input(
                "Or type an exact bin_id to vacate (overrides the dropdown above)",
                value="",
                placeholder="e.g. A-01-01-1",
                help="Lets you target any of the 5,000 bins directly, including ones not "
                     "listed above -- useful when someone asks for a specific bin by name.",
            )

            selected_bin: str | None = dropdown_bin
            if manual_bin_input.strip():
                typed = manual_bin_input.strip()
                match = bins_df[bins_df["bin_id"] == typed]
                if match.empty:
                    st.error(f"Bin '{typed}' does not exist in this warehouse.")
                    selected_bin = None
                else:
                    row0 = match.iloc[0]
                    if int(row0["is_blocked"]) == 1 or int(row0["aisle"]) in blocked_aisles:
                        st.error(f"Bin '{typed}' is currently blocked and cannot be used as a vacancy trigger.")
                        selected_bin = None
                    else:
                        selected_bin = typed
                        st.caption(f"Using typed bin **{typed}** (Zone {row0['zone']}, status: {row0['status']}).")

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button(
                    "Hold & Propose Chain",
                    type="primary",
                    use_container_width=True,
                    disabled=selected_bin is None,
                ):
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
                        st.session_state.pop("db_proof", None)
                        st.session_state["excluded_bins"] = set()
                        st.session_state["alt_count"] = 1
                        if chain is not None:
                            affected = sorted(
                                {selected_bin} | {m.to_bin for m in chain.moves} | {m.from_bin for m in chain.moves}
                            )
                            st.session_state["pending_proof_bin_ids"] = affected
                            st.session_state["pending_proof_before"] = _fetch_bin_rows(DEFAULT_DB_PATH, affected)
                            st.session_state["pending_proof_stamp_before"] = _db_file_stamp(DEFAULT_DB_PATH)
                    finally:
                        conn.close()
                    st.rerun()

            with col_btn2:
                if st.button("Clear Hold", use_container_width=True):
                    prev_vac = st.session_state.pop("active_vacancy", None)
                    st.session_state.pop("active_chain", None)
                    st.session_state.pop("excluded_bins", None)
                    st.session_state.pop("alt_count", None)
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
            manual_pending = st.session_state.get("active_vacancy") is not None
            scn_pending = st.session_state.get("scn_active_vacancy") is not None

            if not manual_pending and not scn_pending:
                st.info("Select a bin on the left and click **Hold & Propose Chain** to generate a rule-checked vacancy chain.")

            if manual_pending:
                _render_vacancy_review(
                    DEFAULT_DB_PATH,
                    skus_df,
                    predicted_picks,
                    float(move_cost_m),
                    blocked_aisles,
                    key_prefix="",
                    mirror_dir=DEFAULT_MIRROR_DIR,
                )

            if scn_pending:
                scn_id = st.session_state.get("scn_id")
                scn_step = st.session_state.get("scn_step")
                scn_name = SCENARIOS.get(scn_id, {}).get("name", "")
                if manual_pending:
                    st.divider()
                st.markdown(
                    f"#### 🎬 From Scenario {scn_id} ('{scn_name}'), Step {scn_step} -- see Tab 5 to step through it"
                )
                _render_vacancy_review(
                    DEFAULT_DB_PATH,
                    skus_df,
                    predicted_picks,
                    float(move_cost_m),
                    blocked_aisles,
                    key_prefix="scn",
                    mirror_dir=DEFAULT_MIRROR_DIR,
                )

            # Proof panels show the LAST decision's result -- deliberately NOT gated on
            # manual_pending/scn_pending, because Approve/Reject clears the pending vacancy
            # on success, which would otherwise hide the very proof it just computed.
            if st.session_state.get("db_proof") or st.session_state.get("scn_db_proof"):
                st.divider()
                _render_db_proof_panel(key_prefix="")
                _render_db_proof_panel(key_prefix="scn")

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

    # ------------------------------------------------------------------
    # TAB 5: LIVE SHIFT PLAYBACK (5 scripted multi-step day scenarios)
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Live Shift Playback")
        st.caption(
            "Each scenario is a sequence of shift 'steps'. At pre-scripted steps, a real bin "
            "empties in the stated zone -- exactly like normal dispatch -- and ShellSwap detects "
            "it and pushes a proposed chain to Tab 1 automatically, no manual bin selection. The "
            "planner still has to Approve, Reject, or ask for an alternative before anything "
            "is written. Runs on the **same shared warehouse** as Tab 1 (`data/shellswap.db`), "
            "so every decision shows up immediately in Tab 1's KPI strip and Tab 4's audit log."
        )
        st.warning(
            "⚠️ Starting a scenario resets the shared warehouse to its seeded Day-0 state first "
            "(same as the sidebar's Reset button) -- any in-progress manual vacancy on Tab 1 is cleared.",
            icon="⚠️",
        )

        scenario_ids = sorted(SCENARIOS.keys())
        scenario_choice = st.selectbox(
            "Choose a scenario",
            options=scenario_ids,
            format_func=lambda i: (
                f"Scenario {i}: {SCENARIOS[i]['name']} "
                f"({SCENARIOS[i]['total_steps']} steps, {len(SCENARIOS[i]['vacancies'])} vacancy event(s))"
            ),
            key="scn_choice",
        )
        spec = SCENARIOS[scenario_choice]

        if st.button("▶ Start / Restart This Scenario", type="primary"):
            with st.spinner("Resetting shared warehouse to seeded Day-0 state..."):
                initialize_warehouse_db(db_path=DEFAULT_DB_PATH, seed=int(seed))
            st.session_state["scn_id"] = scenario_choice
            st.session_state["scn_step"] = 0
            st.session_state["scn_log"] = []
            for key in (
                "scn_active_vacancy", "scn_active_chain", "scn_db_proof",
                "scn_excluded_bins", "scn_alt_count", "scn_no_more_alternatives",
                "active_vacancy", "active_chain", "db_proof",
            ):
                st.session_state.pop(key, None)
            st.success(f"Scenario {scenario_choice} ('{spec['name']}') started on the shared warehouse (reset to Day-0).")
            st.rerun()

        if st.session_state.get("scn_id") != scenario_choice:
            st.info("Click **Start / Restart This Scenario** above to begin stepping through it.")
        else:
            step = st.session_state.get("scn_step", 0)
            total_steps = spec["total_steps"]
            pending = st.session_state.get("scn_active_chain") is not None

            st.progress(min(1.0, step / total_steps) if total_steps else 0.0)
            prog_c1, prog_c2 = st.columns([3, 1])
            with prog_c1:
                st.markdown(f"**Step {step} of {total_steps}** -- Scenario {scenario_choice}: {spec['name']}")
            with prog_c2:
                if st.button(
                    "⏭ Next Step",
                    use_container_width=True,
                    disabled=pending or step >= total_steps,
                    help="Disabled while a proposed chain is awaiting your decision below, "
                         "or once the scenario's last step has been reached.",
                ):
                    new_step = step + 1
                    zone = spec["vacancies"].get(new_step)
                    conn = get_connection(DEFAULT_DB_PATH)
                    try:
                        if zone is None:
                            st.session_state["scn_log"].append(
                                f"Step {new_step}: routine dispatch across the floor -- "
                                "no re-slot-worthy vacancy this step."
                            )
                        else:
                            bin_id = pick_deterministic_vacancy_bin(conn, zone)
                            if bin_id is None:
                                st.session_state["scn_log"].append(
                                    f"Step {new_step}: scripted Zone {zone} vacancy -- no eligible "
                                    "occupied bin left in that zone (already emptied earlier this run)."
                                )
                            else:
                                hold_vacancy_bin(conn, bin_id, force_empty_if_occupied=True)
                                bins_by_id, skus_by_id = load_state_dicts(conn)
                                chain = solve_vacancy_chain(
                                    bin_id,
                                    bins_by_id=bins_by_id,
                                    skus_by_id=skus_by_id,
                                    predicted_picks=predicted_picks,
                                    move_cost_per_move_m=float(move_cost_m),
                                    blocked_aisles=blocked_aisles,
                                )
                                st.session_state["scn_active_vacancy"] = bin_id
                                st.session_state["scn_active_chain"] = chain
                                st.session_state["scn_excluded_bins"] = set()
                                st.session_state["scn_alt_count"] = 1
                                st.session_state.pop("scn_db_proof", None)
                                if chain is not None:
                                    affected = sorted(
                                        {bin_id} | {m.to_bin for m in chain.moves} | {m.from_bin for m in chain.moves}
                                    )
                                    st.session_state["scn_pending_proof_bin_ids"] = affected
                                    st.session_state["scn_pending_proof_before"] = _fetch_bin_rows(DEFAULT_DB_PATH, affected)
                                    st.session_state["scn_pending_proof_stamp_before"] = _db_file_stamp(DEFAULT_DB_PATH)
                                    st.session_state["scn_log"].append(
                                        f"Step {new_step}: bin {bin_id} (Zone {zone}) emptied on dispatch -- "
                                        f"{len(chain.moves)}-move chain proposed, awaiting planner decision below."
                                    )
                                else:
                                    release_held_bin(conn, bin_id)
                                    st.session_state["scn_log"].append(
                                        f"Step {new_step}: bin {bin_id} (Zone {zone}) emptied on dispatch -- "
                                        "no net-positive, rule-safe chain found. Released, no action needed."
                                    )
                        st.session_state["scn_step"] = new_step
                    finally:
                        conn.close()
                    st.rerun()

            if step >= total_steps and not pending:
                st.success("Scenario complete. Start/Restart to run it again, or pick another scenario above.")

            if pending:
                st.info(
                    "A chain is awaiting your decision -- **go to Tab 1** "
                    "(it reviews decisions from both manual triggers and scenario playback in one place)."
                )

            st.divider()
            st.markdown("#### Scenario Log")
            log = st.session_state.get("scn_log", [])
            if not log:
                st.caption("No steps taken yet.")
            else:
                for line in reversed(log):
                    st.text(line)


if __name__ == "__main__":
    main()
