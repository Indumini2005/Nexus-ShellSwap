"""ShellSwap — Shift Planner Dashboard & Evaluation UI (runs locally via Streamlit)."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from shellswap.data_loader import DEFAULT_PROCESSED_DIR
from shellswap.day_scenarios import SCENARIOS, pick_deterministic_vacancy_bin
from shellswap.db import DEFAULT_DB_PATH, DEFAULT_MIRROR_DIR, TAB5_DB_PATH, get_connection, init_schema
from shellswap.forecaster import FastMoverForecaster, build_standing_candidate_queue
from shellswap.gate import (
    StaleStateError,
    approve_chain,
    approve_relocation_chain,
    hold_vacancy_bin,
    load_state_dicts,
    reject_relocation_chain,
    release_held_bin,
    reject_chain,
)
from shellswap.rules_config import RuleConfig, load_rule_config, save_rule_config
from shellswap.scenarios import (
    run_scenario_1_seasonal_surge,
    run_scenario_2_constraint_safety,
    run_scenario_3_human_gate,
    run_scenario_4_no_chain_needed,
)
from shellswap.simulation import run_30_day_replay
from shellswap.solver import (
    ProposedChain,
    RelocationChainProposal,
    fast_mover_sku_set,
    solve_relocation_chain,
    solve_vacancy_chain,
)
from shellswap.validator import MAX_CHAIN_DEPTH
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
    else:
        # Idempotent: adds any tables introduced since this DB file was created (e.g.
        # sales_log for the POS/Inventory demo app) without touching existing data.
        conn = get_connection(db_path)
        try:
            init_schema(conn, reset=False)
        finally:
            conn.close()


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


def _search_bin_or_sku_history(audit_df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Filters the full audit log to rows whose chain actually touched `query`
    (a bin_id or sku_id), parsing each row's `chain_json` rather than relying on
    a brittle SQL LIKE pattern -- so a swap committed 5+ approvals ago still shows up."""
    if audit_df.empty or not query:
        return audit_df.iloc[0:0]
    keep_idx = []
    for idx, row in audit_df.iterrows():
        try:
            moves = json.loads(row["chain_json"])
        except (TypeError, ValueError):
            moves = []
        touched_bins = {row["vacancy_bin_id"]} | {m.get("from_bin") for m in moves} | {m.get("to_bin") for m in moves}
        touched_skus = {m.get("sku_id") for m in moves}
        if query in touched_bins or query in touched_skus:
            keep_idx.append(idx)
    return audit_df.loc[keep_idx]


def _render_glance_result(db_path: Path, q: str) -> None:
    """Looks up `q` (a bin_id or sku_id) live in SQLite and renders its current state plus
    every past Approve/Reject decision that ever touched it. Shared by Tab 1's search box
    and Tab 4's inline "jump" result so both show the identical, live-read proof."""
    conn = get_connection(db_path)
    try:
        bin_row = conn.execute("SELECT * FROM bins WHERE bin_id = ?", (q,)).fetchone()
        sku_info = conn.execute("SELECT * FROM skus WHERE sku_id = ?", (q,)).fetchone()
        sku_bin_rows = (
            conn.execute("SELECT * FROM bins WHERE sku_id = ?", (q,)).fetchall()
            if sku_info is not None
            else []
        )
        audit_df = pd.read_sql_query("SELECT * FROM audit_log ORDER BY id DESC", conn)
    finally:
        conn.close()

    if bin_row is not None:
        st.markdown(f"**Bin `{q}` -- live state right now**")
        st.dataframe(pd.DataFrame([dict(bin_row)]), width="stretch", hide_index=True)
    elif sku_info is not None:
        st.markdown(f"**SKU `{q}` -- {sku_info['description']} -- currently assigned to:**")
        if sku_bin_rows:
            st.dataframe(pd.DataFrame([dict(r) for r in sku_bin_rows]), width="stretch", hide_index=True)
        else:
            st.caption("Not currently assigned to any bin.")
    else:
        st.warning(f"No bin or SKU with id `{q}` exists in this warehouse.")
        return

    hist_df = _search_bin_or_sku_history(audit_df, q)
    st.markdown(f"**Move history touching `{q}`** -- {len(hist_df)} decision(s)")
    if hist_df.empty:
        st.caption("No Approve/Reject decision has ever touched this bin or SKU.")
    else:
        st.dataframe(
            hist_df[["id", "timestamp", "action", "approver", "vacancy_bin_id", "net_delta_d_m", "notes"]],
            width="stretch",
            hide_index=True,
        )


def _render_bin_sku_glance(db_path: Path) -> None:
    """Live search box: type a bin_id or sku_id and see its CURRENT row read straight from
    SQLite plus every past Approve/Reject decision that ever touched it -- so a swap
    committed several approvals ago is still visible here, not just in the last proof panel."""
    with st.expander("🔍 Bin / SKU Glance -- live state + full move history", expanded=False):
        st.caption(
            "Type an exact `bin_id` (e.g. A-01-01-1) or `sku_id` to see what's there right "
            "now, read live from `bins`, plus every Approve/Reject in `audit_log` whose chain "
            "ever moved it -- including decisions made several approvals ago."
        )
        if "glance_query" not in st.session_state:
            st.session_state["glance_query"] = ""
        query = st.text_input(
            "Search bin_id or sku_id",
            key="glance_query",
            placeholder="e.g. A-02-10-3 or a sku_id from Tab 1's queue",
        )
        q = query.strip()
        if not q:
            return
        _render_glance_result(db_path, q)


def _render_alternatives_considered(
    db_path: Path,
    active_vac: str,
    active_chain: "ProposedChain",
    predicted_picks: dict[str, float],
    move_cost_m: float,
    blocked_aisles: set[int],
    rule_config: RuleConfig | None = None,
) -> None:
    """On-demand, read-only preview of the next-best chain(s) the solver would propose if
    the current chain's source bins weren't available -- the same mechanism that powers
    'Suggest Another Set of Moves', just computed for display without touching any state."""
    with st.expander("📊 Why this chain? (next-best alternatives considered)", expanded=False):
        st.caption(
            "Re-runs the identical bounded solver with this chain's source bins excluded, "
            "up to 2 levels deep, so you can see how much net benefit each runner-up gives "
            "up -- without changing anything. This does not enumerate every branch the DFS "
            "pruned; it shows what the solver would pick next if forced away from this one."
        )
        conn = get_connection(db_path)
        try:
            bins_by_id, skus_by_id = load_state_dicts(conn)
        finally:
            conn.close()

        rows = []
        excluded = {m.from_bin for m in active_chain.moves}
        for rank in range(2, 4):
            alt_chain = solve_vacancy_chain(
                active_vac,
                bins_by_id=bins_by_id,
                skus_by_id=skus_by_id,
                predicted_picks=predicted_picks,
                move_cost_per_move_m=move_cost_m,
                blocked_aisles=blocked_aisles,
                excluded_bins=excluded,
                rule_config=rule_config,
                max_moves=(rule_config.max_chain_depth if rule_config else MAX_CHAIN_DEPTH),
            )
            if alt_chain is None:
                break
            rows.append(
                {
                    "Rank": f"#{rank}",
                    "Moves": len(alt_chain.moves),
                    "Net Travel Saved (m/day)": alt_chain.net_delta_d_m,
                    "Net Objective (m/day)": alt_chain.net_objective_m,
                    "Gap vs. Proposed Chain": round(active_chain.net_objective_m - alt_chain.net_objective_m, 2),
                }
            )
            excluded = excluded | {m.from_bin for m in alt_chain.moves}

        if not rows:
            st.caption(
                "No distinct alternative chain exists once this chain's source bins are "
                "excluded -- the proposed chain is the only net-positive option available."
            )
        else:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_chain_floorplan(db_path: Path, active_vac: str, active_chain: "ProposedChain") -> None:
    """Small aisle/rack scatter showing exactly which bins the proposed chain touches,
    colored by role and connected by the move direction -- so the chain in the table above
    has a spatial picture, not just text."""
    with st.expander("🗺️ Chain floorplan (aisle vs. rack)", expanded=False):
        affected_ids = sorted(
            {active_vac} | {m.from_bin for m in active_chain.moves} | {m.to_bin for m in active_chain.moves}
        )
        conn = get_connection(db_path)
        try:
            placeholders = ",".join("?" for _ in affected_ids)
            rows = conn.execute(
                f"SELECT bin_id, zone, aisle, rack, level FROM bins WHERE bin_id IN ({placeholders})",
                affected_ids,
            ).fetchall()
        finally:
            conn.close()
        bin_pos = {r["bin_id"]: dict(r) for r in rows}

        zone_bands = pd.DataFrame(
            [
                {"zone": "A", "aisle_start": 0.5, "aisle_end": 5.5},
                {"zone": "B", "aisle_start": 5.5, "aisle_end": 15.5},
                {"zone": "C", "aisle_start": 15.5, "aisle_end": 30.5},
                {"zone": "D", "aisle_start": 30.5, "aisle_end": 50.5},
            ]
        )
        band_chart = (
            alt.Chart(zone_bands)
            .mark_rect(opacity=0.12)
            .encode(
                x=alt.X("aisle_start:Q", title="Aisle (closer to dispatch -> farther)", scale=alt.Scale(domain=[0, 51])),
                x2="aisle_end:Q",
                y=alt.value(0),
                y2=alt.value(260),
                color=alt.Color("zone:N", legend=alt.Legend(title="Zone")),
            )
        )

        dest_ids = {m.to_bin for m in active_chain.moves}
        point_rows = [
            {
                "bin_id": bid,
                "aisle": p["aisle"],
                "rack": p["rack"],
                "zone": p["zone"],
                "role": "Vacancy" if bid == active_vac else ("Destination" if bid in dest_ids else "Source"),
            }
            for bid, p in bin_pos.items()
        ]
        points_df = pd.DataFrame(point_rows)
        points_chart = (
            alt.Chart(points_df)
            .mark_circle(size=200)
            .encode(
                x=alt.X("aisle:Q", scale=alt.Scale(domain=[0, 51])),
                y=alt.Y("rack:Q", title="Rack", scale=alt.Scale(domain=[0, 26])),
                color=alt.Color(
                    "role:N",
                    scale=alt.Scale(
                        domain=["Vacancy", "Source", "Destination"],
                        range=["#888888", "#e45756", "#54a24b"],
                    ),
                ),
                tooltip=["bin_id", "zone", "role", "aisle", "rack"],
            )
        )
        text_chart = points_chart.mark_text(dy=-14, fontSize=10).encode(text="bin_id:N")

        move_rows = []
        for m in active_chain.moves:
            pf, pt = bin_pos.get(m.from_bin), bin_pos.get(m.to_bin)
            if pf and pt:
                move_rows.append(
                    {"step": m.step, "x": pf["aisle"], "y": pf["rack"], "x2": pt["aisle"], "y2": pt["rack"]}
                )
        layers = [band_chart]
        if move_rows:
            arrow_chart = (
                alt.Chart(pd.DataFrame(move_rows))
                .mark_rule(strokeWidth=2, color="#4c78a8")
                .encode(x="x:Q", y="y:Q", x2="x2:Q", y2="y2:Q")
            )
            layers.append(arrow_chart)
        layers += [points_chart, text_chart]

        chart = alt.layer(*layers).properties(height=260)
        st.altair_chart(chart, width="stretch")
        st.caption("Grey = the vacancy that triggered this chain · Red = bins losing their SKU · Green = bins receiving a SKU.")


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
        st.dataframe(merged, width="stretch", hide_index=True)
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
    rule_config: RuleConfig | None = None,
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
    # Two columns per row (not four across) so each metric's value has enough width to
    # avoid Streamlit's ellipsis truncation at narrower browser/window widths.
    m1, m2 = st.columns(2)
    m1.metric("Net Travel Saved", f"{active_chain.net_delta_d_m:+.1f} m/day")
    m2.metric("Move-Effort Cost", f"{active_chain.move_cost_m:.1f} m/day")
    m3, m4 = st.columns(2)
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
    st.dataframe(pd.DataFrame(chain_rows), width="stretch", hide_index=True)

    if active_chain.validation.warnings:
        st.warning("Advisory Warnings: " + " | ".join(active_chain.validation.warnings))

    _render_alternatives_considered(
        db_path, active_vac, active_chain, predicted_picks, move_cost_m, blocked_aisles, rule_config
    )
    _render_chain_floorplan(db_path, active_vac, active_chain)

    approver_name = st.text_input("Planner Name / ID", value="Shift Planner", key=k("approver_name_input"))
    gate_c1, gate_c2, gate_c3 = st.columns(3)
    with gate_c1:
        if st.button("✅ Approve & Commit Chain", type="primary", width="stretch", key=k("approve_btn")):
            conn = get_connection(db_path)
            try:
                audit_id = approve_chain(
                    conn,
                    active_chain,
                    approver=approver_name,
                    blocked_aisles=blocked_aisles,
                    mirror_dir=mirror_dir,
                    rule_config=rule_config,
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
                st.session_state.pop(k("external_trigger"), None)
                st.session_state[k("last_decision")] = ("APPROVE", audit_id, active_vac, len(active_chain.moves))
                st.success(f"Chain committed atomically! Audit Log ID #{audit_id} recorded.")
            except StaleStateError as exc:
                st.error(str(exc))
            finally:
                conn.close()
            st.rerun()

    with gate_c2:
        if st.button("❌ Reject (No Inventory Change)", width="stretch", key=k("reject_btn")):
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
                st.session_state.pop(k("external_trigger"), None)
                st.session_state[k("last_decision")] = ("REJECT", audit_id, active_vac, len(active_chain.moves))
                st.info(f"Rejected. Database bin assignments unchanged (Audit Log ID #{audit_id}).")
            finally:
                conn.close()
            st.rerun()

    with gate_c3:
        if st.button(
            "🔄 Suggest Another Set of Moves",
            width="stretch",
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
                    rule_config=rule_config,
                    max_moves=(rule_config.max_chain_depth if rule_config else MAX_CHAIN_DEPTH),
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


def _render_relocation_review(
    db_path: Path,
    skus_df: pd.DataFrame,
    blocked_aisles: set[int],
    rule_config: RuleConfig,
    mirror_dir: Path | None = DEFAULT_MIRROR_DIR,
) -> None:
    """Renders the relocation-chain proposal + Approve/Reject gate for Tab 1's
    'Relocate Item to Another Bin' action on an OCCUPIED bin.

    Distinct from _render_vacancy_review / 'Hold & Propose Chain': the selected bin's
    existing occupant is never discarded. ShellSwap first looks for a whole chain of
    moves that profitably backfills the bin (identical economics/rules to any other
    vacancy chain), then guarantees the occupant itself a landing spot -- preferably
    the chain's own emptied hinge bin, so nothing extra is left vacant."""
    proposal: RelocationChainProposal | None = st.session_state.get("active_relocation")
    not_found_bin = st.session_state.get("relocation_not_found_bin")

    if proposal is None:
        if not_found_bin:
            st.warning(
                f"No valid destination is currently available for the item in "
                f"**{not_found_bin}** (temperature zone, weight limit, and size class "
                "must all fit, among bins not already occupied or blocked) -- no "
                "relocation proposed, rather than one that would discard it."
            )
        return

    sku_desc_map = dict(zip(skus_df["sku_id"], skus_df["description"]))
    desc = str(sku_desc_map.get(proposal.relocated_sku_id, ""))[:60]
    mover_label = "fast-mover" if proposal.is_fast_mover else "slow-mover"
    chain = proposal.backfill_chain

    if chain is not None:
        st.success(
            f"Proposed Relocation ({proposal.total_moves} moves total): a "
            f"{len(chain.moves)}-move profitable chain backfills **{proposal.source_bin}**, "
            f"and its current item **{proposal.relocated_sku_id}** ({mover_label}) "
            f"lands at **{proposal.relocated_to_bin}**"
        )
        m1, m2 = st.columns(2)
        m1.metric("Backfill Net Travel Saved", f"{chain.net_delta_d_m:+.1f} m/day")
        m2.metric("Backfill Move-Effort Cost", f"{chain.move_cost_m:.1f} m/day")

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
            for mv in chain.moves
        ]
        st.dataframe(pd.DataFrame(chain_rows), width="stretch", hide_index=True)
        if chain.validation.warnings:
            st.warning("Backfill Advisory Warnings: " + " | ".join(chain.validation.warnings))
    else:
        st.success(
            f"Proposed Relocation: no profitable backfill chain was found for "
            f"**{proposal.source_bin}** (it will simply end up empty). Its current item "
            f"**{proposal.relocated_sku_id}** ({mover_label}) moves to "
            f"**{proposal.relocated_to_bin}**."
        )

    st.markdown(f"**Relocated item:** {proposal.relocated_sku_id} -- {desc}")
    r1, r2 = st.columns(2)
    r1.metric("Its Distance Before", f"{proposal.relocated_d_old_m:.1f} m")
    r2.metric("Its Distance After", f"{proposal.relocated_d_new_m:.1f} m")

    if proposal.is_demotion:
        st.warning(
            f"⚠️ This is a **demotion**: {proposal.relocated_sku_id} is a fast-mover, but "
            f"the only valid destination found for it is farther from dispatch "
            f"({proposal.relocated_d_old_m:.1f} m -> {proposal.relocated_d_new_m:.1f} m)."
        )
    if proposal.relocation_validation.warnings:
        st.warning("Relocated-Item Advisory Warnings: " + " | ".join(proposal.relocation_validation.warnings))

    approver_name = st.text_input("Planner Name / ID", value="Shift Planner", key="reloc_approver_name_input")
    rc1, rc2 = st.columns(2)
    affected = sorted(
        {proposal.source_bin, proposal.relocated_to_bin}
        | ({m.to_bin for m in chain.moves} | {m.from_bin for m in chain.moves} if chain else set())
    )
    with rc1:
        if st.button("✅ Approve & Commit Relocation", type="primary", width="stretch", key="reloc_approve_btn"):
            conn = get_connection(db_path)
            try:
                before = _fetch_bin_rows(db_path, affected)
                stamp_before = _db_file_stamp(db_path)
                audit_id = approve_relocation_chain(
                    conn,
                    proposal,
                    approver=approver_name,
                    blocked_aisles=blocked_aisles,
                    rule_config=rule_config,
                    mirror_dir=mirror_dir,
                )
                st.session_state["reloc_db_proof"] = {
                    "action": "APPROVE",
                    "audit_id": audit_id,
                    "bin_ids": affected,
                    "before": before,
                    "after": _fetch_bin_rows(db_path, affected),
                    "stamp_before": stamp_before,
                    "stamp_after": _db_file_stamp(db_path),
                    "db_path": str(db_path),
                }
                st.session_state.pop("active_relocation", None)
                st.session_state.pop("relocation_not_found_bin", None)
                st.success(f"Relocation committed! Audit Log ID #{audit_id} recorded.")
            except StaleStateError as exc:
                st.error(str(exc))
            finally:
                conn.close()
            st.rerun()

    with rc2:
        if st.button("❌ Reject (No Inventory Change)", width="stretch", key="reloc_reject_btn"):
            conn = get_connection(db_path)
            try:
                before = _fetch_bin_rows(db_path, affected)
                stamp_before = _db_file_stamp(db_path)
                audit_id = reject_relocation_chain(conn, proposal, approver=approver_name, mirror_dir=mirror_dir)
                st.session_state["reloc_db_proof"] = {
                    "action": "REJECT",
                    "audit_id": audit_id,
                    "bin_ids": affected,
                    "before": before,
                    "after": _fetch_bin_rows(db_path, affected),
                    "stamp_before": stamp_before,
                    "stamp_after": _db_file_stamp(db_path),
                    "db_path": str(db_path),
                }
            finally:
                conn.close()
            st.session_state.pop("active_relocation", None)
            st.session_state.pop("relocation_not_found_bin", None)
            st.info(f"Rejected. Database bin assignments unchanged (Audit Log ID #{audit_id}).")
            st.rerun()


def main() -> None:
    ensure_db_ready(DEFAULT_DB_PATH, seed=42)
    ensure_db_ready(TAB5_DB_PATH, seed=42)

    # Tab 4's "Open This Bin in Tab 1 Glance" button can't write directly into
    # st.session_state["glance_query"] once Tab 1 has already instantiated that
    # text_input widget this run -- Streamlit forbids mutating a widget's key after
    # it's been created. So it stages the value here, and we apply it before Tab 1
    # renders (i.e. before the widget exists yet in this script run).
    if "glance_query_pending" in st.session_state:
        st.session_state["glance_query"] = st.session_state.pop("glance_query_pending")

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

        with st.expander("⚙️ Tune Safety Rule Thresholds"):
            conn = get_connection(DEFAULT_DB_PATH)
            try:
                saved_cfg = load_rule_config(conn)
            finally:
                conn.close()
            st.caption("Defaults match ShellSwap's original hard-coded rules. Nothing changes until you edit a value and Save.")
            urgent_days = st.number_input(
                "Urgent-expiry threshold (days)",
                min_value=1,
                max_value=90,
                value=saved_cfg.urgent_expiry_days,
                help="Perishables at or under this many days left cannot be demoted farther from dispatch.",
            )
            high_rack_days = st.number_input(
                "Perishable high-rack threshold (days)",
                min_value=1,
                max_value=180,
                value=saved_cfg.perishable_high_rack_expiry_days,
                help="Perishables at or under this many days left cannot be placed on top rack level 4.",
            )
            max_depth = st.slider(
                "Max chain depth (k)",
                min_value=2,
                max_value=7,
                value=saved_cfg.max_chain_depth,
                help="Upper bound on how many moves a proposed vacancy chain may contain.",
            )
            near_limit = st.slider(
                "Near-weight-limit warning ratio",
                min_value=0.50,
                max_value=0.99,
                value=saved_cfg.near_weight_limit_ratio,
                step=0.01,
                help="A move triggers an advisory warning once the SKU's weight exceeds this fraction of the destination bin's limit.",
            )
            rule_config = RuleConfig(
                urgent_expiry_days=int(urgent_days),
                perishable_high_rack_expiry_days=int(high_rack_days),
                max_chain_depth=int(max_depth),
                near_weight_limit_ratio=float(near_limit),
            )
            if st.button("💾 Save Rule Thresholds", width="stretch"):
                conn = get_connection(DEFAULT_DB_PATH)
                try:
                    save_rule_config(conn, rule_config)
                finally:
                    conn.close()
                st.success("Rule thresholds saved -- applied immediately and will persist across restarts.")
                st.rerun()
            if rule_config != saved_cfg:
                st.caption("Unsaved edits above are already applied to this session -- click Save to persist them.")

        if st.button("Reset to Seeded Day-0 Warehouse", width="stretch"):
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
    fast_mover_skus = fast_mover_sku_set(predicted_picks)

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

        # Bins flagged 'held' by something other than this dashboard's own manual trigger
        # or Tab 5's scripted playback -- chiefly the POS/Inventory demo app (pos_app.py)
        # writing into this same shared database. A real planner would be notified by
        # their WMS; here, this banner stands in for that notification.
        tracked_vacancies = {
            st.session_state.get("active_vacancy"),
            st.session_state.get("scn_active_vacancy"),
        }
        external_held_df = bins_df[
            (bins_df["status"] == "held") & (~bins_df["bin_id"].isin(tracked_vacancies))
        ]
        if not external_held_df.empty:
            st.warning(
                f"🔔 {len(external_held_df)} bin(s) emptied outside this dashboard "
                "(e.g. by the Inventory/POS demo app) and are waiting to be picked up.",
                icon="🔔",
            )
            ext_c1, ext_c2 = st.columns([3, 1])
            with ext_c1:
                external_pick = st.selectbox(
                    "Externally-triggered vacancy",
                    options=external_held_df["bin_id"].tolist(),
                    key="external_vac_pick",
                )
            with ext_c2:
                st.write("")
                st.write("")
                if st.button("📥 Check for New Vacancies", type="primary", width="stretch"):
                    conn = get_connection(DEFAULT_DB_PATH)
                    try:
                        bins_by_id, skus_by_id = load_state_dicts(conn)
                        ext_chain = solve_vacancy_chain(
                            external_pick,
                            bins_by_id=bins_by_id,
                            skus_by_id=skus_by_id,
                            predicted_picks=predicted_picks,
                            move_cost_per_move_m=float(move_cost_m),
                            blocked_aisles=blocked_aisles,
                            rule_config=rule_config,
                            max_moves=rule_config.max_chain_depth,
                        )
                        st.session_state["active_vacancy"] = external_pick
                        st.session_state["active_chain"] = ext_chain
                        st.session_state.pop("db_proof", None)
                        st.session_state["excluded_bins"] = set()
                        st.session_state["alt_count"] = 1
                        st.session_state["external_trigger"] = True
                        if ext_chain is not None:
                            affected = sorted(
                                {external_pick} | {m.to_bin for m in ext_chain.moves} | {m.from_bin for m in ext_chain.moves}
                            )
                            st.session_state["pending_proof_bin_ids"] = affected
                            st.session_state["pending_proof_before"] = _fetch_bin_rows(DEFAULT_DB_PATH, affected)
                            st.session_state["pending_proof_stamp_before"] = _db_file_stamp(DEFAULT_DB_PATH)
                    finally:
                        conn.close()
                    st.rerun()
            st.divider()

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

            selected_bin_is_occupied = False
            if selected_bin is not None:
                sel_row = bins_df[bins_df["bin_id"] == selected_bin]
                if not sel_row.empty:
                    selected_bin_is_occupied = bool(sel_row.iloc[0]["status"] == "occupied")

            if selected_bin_is_occupied:
                st.warning(
                    f"**{selected_bin}** is currently occupied. **Hold & Propose Chain** only "
                    "works on an already-empty/held vacancy, since it simulates a dispatch/sale -- "
                    "it won't run here. Only **↪ Relocate Item to Another Bin** (below) is "
                    "available for this bin, to move its current item elsewhere without discarding it."
                )

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button(
                    "Hold & Propose Chain",
                    type="primary",
                    width="stretch",
                    disabled=selected_bin is None or selected_bin_is_occupied,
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
                            rule_config=rule_config,
                            max_moves=rule_config.max_chain_depth,
                        )
                        st.session_state["active_vacancy"] = selected_bin
                        st.session_state["active_chain"] = chain
                        st.session_state.pop("db_proof", None)
                        st.session_state["excluded_bins"] = set()
                        st.session_state["alt_count"] = 1
                        st.session_state.pop("external_trigger", None)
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
                if st.button("Clear Hold", width="stretch"):
                    prev_vac = st.session_state.pop("active_vacancy", None)
                    st.session_state.pop("active_chain", None)
                    st.session_state.pop("excluded_bins", None)
                    st.session_state.pop("alt_count", None)
                    st.session_state.pop("external_trigger", None)
                    if prev_vac:
                        conn = get_connection(DEFAULT_DB_PATH)
                        try:
                            release_held_bin(conn, prev_vac)
                        finally:
                            conn.close()
                    st.rerun()

            if st.button(
                "↪ Relocate Item to Another Bin",
                width="stretch",
                disabled=not selected_bin_is_occupied,
                help="Unlike 'Hold & Propose Chain' (which simulates a dispatch/sale and "
                     "discards this bin's current item), this looks for a whole chain of "
                     "moves that profitably backfills this bin, then guarantees its current "
                     "item a landing spot elsewhere -- nothing is discarded. Only enabled "
                     "when the selected bin is currently occupied.",
            ):
                conn = get_connection(DEFAULT_DB_PATH)
                try:
                    bins_by_id, skus_by_id = load_state_dicts(conn)
                    proposal = solve_relocation_chain(
                        selected_bin,
                        bins_by_id=bins_by_id,
                        skus_by_id=skus_by_id,
                        predicted_picks=predicted_picks,
                        fast_mover_skus=fast_mover_skus,
                        move_cost_per_move_m=float(move_cost_m),
                        blocked_aisles=blocked_aisles,
                        rule_config=rule_config,
                    )
                finally:
                    conn.close()
                st.session_state["active_relocation"] = proposal
                st.session_state["relocation_not_found_bin"] = selected_bin if proposal is None else None
                st.session_state.pop("reloc_db_proof", None)
                st.rerun()

            st.markdown("**Standing Candidate Queue (Top Misplaced SKUs)**")
            st.dataframe(
                queue_df[["bin_id", "sku_id", "zone", "distance_m", "pred_picks", "potential_saving"]].head(8),
                width="stretch",
                hide_index=True,
            )

        with right_col:
            manual_pending = st.session_state.get("active_vacancy") is not None
            scn_pending = st.session_state.get("scn_active_vacancy") is not None
            reloc_pending = (
                st.session_state.get("active_relocation") is not None
                or st.session_state.get("relocation_not_found_bin") is not None
            )

            if not manual_pending and not scn_pending and not reloc_pending:
                st.info("Select a bin on the left and click **Hold & Propose Chain** to generate a rule-checked vacancy chain.")

            if manual_pending:
                if st.session_state.get("external_trigger"):
                    st.markdown("#### 🔔 Externally-Triggered Vacancy (from the Inventory/POS app)")
                _render_vacancy_review(
                    DEFAULT_DB_PATH,
                    skus_df,
                    predicted_picks,
                    float(move_cost_m),
                    blocked_aisles,
                    key_prefix="",
                    mirror_dir=DEFAULT_MIRROR_DIR,
                    rule_config=rule_config,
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
                    TAB5_DB_PATH,
                    skus_df,
                    predicted_picks,
                    float(move_cost_m),
                    blocked_aisles,
                    key_prefix="scn",
                    mirror_dir=None,
                    rule_config=rule_config,
                )

            if reloc_pending:
                if manual_pending or scn_pending:
                    st.divider()
                st.markdown("#### ↪ Manual Relocation Review")
                _render_relocation_review(
                    DEFAULT_DB_PATH,
                    skus_df,
                    blocked_aisles,
                    rule_config,
                    mirror_dir=DEFAULT_MIRROR_DIR,
                )

            # Proof panels show the LAST decision's result -- deliberately NOT gated on
            # manual_pending/scn_pending, because Approve/Reject clears the pending vacancy
            # on success, which would otherwise hide the very proof it just computed.
            if st.session_state.get("db_proof") or st.session_state.get("scn_db_proof") or st.session_state.get("reloc_db_proof"):
                st.divider()
                _render_db_proof_panel(key_prefix="")
                _render_db_proof_panel(key_prefix="scn")
                _render_db_proof_panel(key_prefix="reloc")

        st.divider()
        _render_bin_sku_glance(DEFAULT_DB_PATH)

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
                width="stretch",
                hide_index=True,
            )

            st.download_button(
                "⬇️ Download Daily KPI Series (CSV)",
                data=series_df.to_csv(index=False).encode("utf-8"),
                file_name=f"shellswap_30day_kpi_series_seed{report_dict['seed']}.csv",
                mime="text/csv",
                help="The exact daily_series rows behind the two charts above -- drop straight into the pitch deck.",
            )

            st.divider()
            st.markdown("**Robustness Check: Overlay a Second Random Seed**")
            st.caption(
                "Runs the identical 30-day replay logic with a different RNG seed (different "
                "daily vacancy sampling) so the KPI trend above can be checked against a second, "
                "independent run rather than trusting a single seed. This run is computed live "
                "and is not cached to disk."
            )
            alt_seed = st.number_input(
                "Alternate seed", min_value=1, max_value=9999, value=int(seed) + 1, step=1, key="alt_seed"
            )
            if st.button("Run Overlay With Alternate Seed"):
                with st.spinner(f"Running 30-day replay with seed {int(alt_seed)}..."):
                    conn = get_connection(DEFAULT_DB_PATH)
                    try:
                        alt_rep = run_30_day_replay(
                            conn, seed=int(alt_seed), move_cost_per_move_m=float(move_cost_m)
                        )
                        st.session_state["alt_replay_report"] = alt_rep.to_dict()
                    finally:
                        conn.close()
                st.success(f"Overlay run complete for seed {int(alt_seed)}.")

            alt_report = st.session_state.get("alt_replay_report")
            if alt_report:
                alt_series_df = pd.DataFrame(alt_report["daily_series"])
                overlay_df = (
                    series_df.set_index("day_idx")[["shellswap_zone_a_fast_pct"]]
                    .rename(columns={"shellswap_zone_a_fast_pct": f"ShellSwap (seed {report_dict['seed']})"})
                    .join(
                        alt_series_df.set_index("day_idx")[["shellswap_zone_a_fast_pct"]].rename(
                            columns={"shellswap_zone_a_fast_pct": f"ShellSwap (seed {alt_report['seed']})"}
                        ),
                        how="outer",
                    )
                )
                st.markdown("**Zone A Fast-Mover Share -- Two Seeds Overlaid**")
                st.line_chart(overlay_df)
                st.caption(
                    f"Day-30 result: seed {report_dict['seed']} -> "
                    f"{report_dict['zone_a_fast_day30_shellswap_pct']}% · "
                    f"seed {alt_report['seed']} -> {alt_report['zone_a_fast_day30_shellswap_pct']}%"
                )

    # ------------------------------------------------------------------
    # TAB 3: 4 REVIEWER SCENARIOS
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Repeatable Competition Scenarios (Proposal Section 06)")
        if st.button("Run All 4 Reviewer Scenarios", type="primary"):
            with st.spinner("Running Scenarios 1-4 on isolated DB clones..."):
                s1 = run_scenario_1_seasonal_surge(DEFAULT_DB_PATH)
                s2 = run_scenario_2_constraint_safety(DEFAULT_DB_PATH)
                s3 = run_scenario_3_human_gate(DEFAULT_DB_PATH)
                s4 = run_scenario_4_no_chain_needed(DEFAULT_DB_PATH)
                st.session_state["scenario_results"] = (s1, s2, s3, s4)

        res_tuple = st.session_state.get("scenario_results")
        if res_tuple and len(res_tuple) == 4:
            s1, s2, s3, s4 = res_tuple
            with st.expander(f"✅ {s1['scenario']} — {s1['chain_length']} moves, {s1['net_delta_d_m']:+.1f} m/day saved", expanded=True):
                st.write(s1["plain_summary"])
                st.dataframe(pd.DataFrame(s1["moves"]), width="stretch", hide_index=True)

            with st.expander(f"✅ {s2['scenario']} — Blocked Aisle {s2['blocked_aisle']} & Frozen SKU {s2['injected_frozen_sku']} respected", expanded=True):
                st.write("Direct unsafe temperature test rejected:", s2["unsafe_temp_rejected"])
                st.write("Direct blocked aisle test rejected:", s2["unsafe_aisle_rejected"])
                st.write("Solver result:", s2["plain_summary"])
                if s2["moves"]:
                    st.dataframe(pd.DataFrame(s2["moves"]), width="stretch", hide_index=True)

            with st.expander("✅ " + s3["scenario"] + " — Reject preserves DB; Approve commits & logs", expanded=True):
                st.write(
                    f"DB unchanged after Reject: `{s3['db_unchanged_after_reject']}` | "
                    f"DB updated after Approve: `{s3['db_updated_after_approve']}`"
                )
                st.dataframe(pd.DataFrame(s3["audit_entries"]), width="stretch", hide_index=True)

            with st.expander(
                f"✅ {s4['scenario']} — correctly declined at a {s4['move_cost_per_move_m']:,.0f} m/day move cost",
                expanded=True,
            ):
                st.write(s4["plain_summary"])
                st.caption(
                    "This scenario proves 'No Chain' is a deliberate, tested solver output -- not "
                    "a missing feature -- for the case where no cascade's travel saving clears the "
                    "move-effort cost (Assumption A5)."
                )
        else:
            st.info("Click **Run All 4 Reviewer Scenarios** to verify Seasonal Surge, Constraint Safety, Human Gate, and No-Chain-Needed end-to-end.")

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

        st.dataframe(zone_df, width="stretch", hide_index=True)

        st.markdown("**Fast-Mover Slotting Heatmap (Aisle × Level)**")
        st.caption(
            "Green = that aisle/level mostly holds top-20% velocity SKUs (well-slotted); "
            "red = mostly slower movers (slotting drift). Zone bands: A = aisles 1-5, "
            "B = 6-15, C = 16-30, D = 31-50 -- so this is the same Zone A fast-mover share "
            "KPI from the top strip, broken out spatially instead of as one number."
        )
        conn = get_connection(DEFAULT_DB_PATH)
        try:
            fast_rows = conn.execute(
                """
                SELECT sku_id FROM pick_history WHERE day_idx < 90
                GROUP BY sku_id ORDER BY SUM(picks) DESC, sku_id ASC LIMIT 800
                """
            ).fetchall()
            fast_set = {r[0] for r in fast_rows}
            bins_full = pd.read_sql_query(
                "SELECT bin_id, zone, aisle, level, status, sku_id FROM bins", conn
            )
        finally:
            conn.close()
        bins_full["is_fast"] = bins_full["sku_id"].isin(fast_set)
        heat_agg = (
            bins_full.groupby(["aisle", "level"])
            .agg(
                zone=("zone", "first"),
                occupied=("status", lambda s: int((s == "occupied").sum())),
                fast=("is_fast", "sum"),
                total=("bin_id", "count"),
            )
            .reset_index()
        )
        # NaN (not 0) for cells with no occupied bins at all -- otherwise an empty cell
        # would paint bright red ("0% fast-mover") indistinguishably from a cell that's
        # fully occupied by slow movers, which is a different, worse situation.
        heat_agg["fast_pct"] = (100.0 * heat_agg["fast"] / heat_agg["occupied"].replace(0, np.nan)).round(1)
        heatmap = (
            alt.Chart(heat_agg)
            .mark_rect()
            .encode(
                x=alt.X("aisle:O", title="Aisle (1 = closest to dispatch .. 50 = farthest)"),
                y=alt.Y("level:O", title="Level"),
                color=alt.condition(
                    "isValid(datum.fast_pct)",
                    alt.Color(
                        "fast_pct:Q",
                        scale=alt.Scale(scheme="redyellowgreen", domain=[0, 100]),
                        title="% Occupied = Fast-Mover SKU",
                    ),
                    alt.value("#2b2b2b"),
                ),
                tooltip=["aisle", "level", "zone", "fast_pct", "occupied", "total"],
            )
            .properties(height=180)
        )
        st.altair_chart(heatmap, width="stretch")
        st.caption("Dark grey = no occupied bins in that aisle/level right now (e.g. all empty or held), not 0% fast-mover.")

        st.markdown("**Audit Log (`audit_log` SQLite table + CSV mirror)**")
        if audit_df.empty:
            st.caption("No Approve/Reject decisions committed yet. Use Tab 1 to approve or reject a chain.")
        else:
            st.dataframe(audit_df, width="stretch", hide_index=True)

            st.markdown("**Jump to Bin/SKU Glance**")
            jump_id = st.selectbox(
                "Pick an audit entry to inspect its vacancy bin",
                options=audit_df["id"].tolist(),
                format_func=lambda i: (
                    f"#{i} -- {audit_df.loc[audit_df['id'] == i, 'action'].iloc[0]} -- "
                    f"{audit_df.loc[audit_df['id'] == i, 'vacancy_bin_id'].iloc[0]} -- "
                    f"{audit_df.loc[audit_df['id'] == i, 'timestamp'].iloc[0]}"
                ),
                key="audit_jump_pick",
            )
            if st.button("🔍 Open This Bin's Glance"):
                jump_bin = audit_df.loc[audit_df["id"] == jump_id, "vacancy_bin_id"].iloc[0]
                # Streamlit can't programmatically switch the visible tab, so this result
                # renders right here instead of asking the planner to go find Tab 1 -- it
                # also stages the same bin into Tab 1's search box (via the pending-key
                # handoff in main()) as a convenience if they do switch over.
                st.session_state["glance_jump_result"] = jump_bin
                st.session_state["glance_query_pending"] = jump_bin

            jump_result = st.session_state.get("glance_jump_result")
            if jump_result:
                st.divider()
                st.caption(f"Showing live state + history for `{jump_result}` (also staged into Tab 1's 🔍 Glance search box):")
                _render_glance_result(DEFAULT_DB_PATH, jump_result)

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
            "is written. Runs on its **own isolated warehouse** (`data/shellswap_tab5.db`), "
            "separate from the shared `data/shellswap.db` that Tab 1-4 and the POS app use -- "
            "starting or stepping through a scenario here never resets or disturbs that shared state."
        )
        st.warning(
            "⚠️ Starting a scenario resets Tab 5's own isolated warehouse to its seeded Day-0 "
            "state -- it does not touch the shared warehouse used by Tabs 1-4 or the POS app.",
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
            with st.spinner("Resetting Tab 5's isolated warehouse to seeded Day-0 state..."):
                initialize_warehouse_db(db_path=TAB5_DB_PATH, seed=int(seed))
            st.session_state["scn_id"] = scenario_choice
            st.session_state["scn_step"] = 0
            st.session_state["scn_log"] = []
            for key in (
                "scn_active_vacancy", "scn_active_chain", "scn_db_proof",
                "scn_excluded_bins", "scn_alt_count", "scn_no_more_alternatives",
            ):
                st.session_state.pop(key, None)
            st.success(f"Scenario {scenario_choice} ('{spec['name']}') started on Tab 5's isolated warehouse (reset to Day-0).")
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
                    width="stretch",
                    disabled=pending or step >= total_steps,
                    help="Disabled while a proposed chain is awaiting your decision below, "
                         "or once the scenario's last step has been reached.",
                ):
                    new_step = step + 1
                    zone = spec["vacancies"].get(new_step)
                    conn = get_connection(TAB5_DB_PATH)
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
                                    rule_config=rule_config,
                                    max_moves=rule_config.max_chain_depth,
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
                                    st.session_state["scn_pending_proof_before"] = _fetch_bin_rows(TAB5_DB_PATH, affected)
                                    st.session_state["scn_pending_proof_stamp_before"] = _db_file_stamp(TAB5_DB_PATH)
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
