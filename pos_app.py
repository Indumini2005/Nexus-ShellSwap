"""ShellSwap -- Point-of-Sale / Inventory Simulator (demo app, separate process).

Stands in for a warehouse's real POS/WMS: it reads and writes the SAME SQLite database
as the main ShellSwap Planner Dashboard (`data/shellswap.db`). Recording a sale here
empties a bin and flags it 'held' using the identical mechanism ShellSwap itself uses
(`hold_vacancy_bin`) -- the main dashboard's Tab 1 then detects that externally-triggered
vacancy and proposes a re-slotting chain, same as Tab 5's scripted playback but driven by
a real external system instead of a script.

Run it alongside the main app on a different port:
    streamlit run app.py --server.port 8501
    streamlit run pos_app.py --server.port 8502
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from shellswap.db import DEFAULT_DB_PATH, get_connection, init_schema
from shellswap.gate import hold_vacancy_bin
from shellswap.warehouse_gen import initialize_warehouse_db

st.set_page_config(page_title="ShellSwap · POS / Inventory", page_icon="🛒", layout="wide")


def ensure_db_ready(db_path: Path, seed: int = 42) -> None:
    if not db_path.exists():
        with st.spinner("Initializing seeded warehouse (normally the main ShellSwap app does this first)..."):
            initialize_warehouse_db(db_path=db_path, seed=seed)
    else:
        conn = get_connection(db_path)
        try:
            init_schema(conn, reset=False)
        finally:
            conn.close()


def main() -> None:
    ensure_db_ready(DEFAULT_DB_PATH)

    st.title("🛒 Inventory & Sales Desk (Demo)")
    st.caption(
        "Stand-in for the warehouse's real POS / WMS system -- reads and writes the "
        "**same SQLite database** as the ShellSwap Planner Dashboard "
        "(`data/shellswap.db`). Run both apps side by side: record a sale here, then "
        "switch to ShellSwap's Tab 1 and click **Check for New Vacancies** to see it "
        "detect the emptied bin and propose a re-slotting chain -- a real external "
        "system triggering ShellSwap, not a scripted scenario."
    )

    conn = get_connection(DEFAULT_DB_PATH)
    try:
        bins_df = pd.read_sql_query(
            """
            SELECT b.bin_id, b.zone, b.aisle, b.distance_m, b.sku_id, s.description
            FROM bins b JOIN skus s ON b.sku_id = s.sku_id
            WHERE b.status = 'occupied' AND b.is_blocked = 0
            ORDER BY b.bin_id
            """,
            conn,
        )
        held_count = conn.execute("SELECT COUNT(*) FROM bins WHERE status = 'held'").fetchone()[0]
        sales_df = pd.read_sql_query("SELECT * FROM sales_log ORDER BY id DESC LIMIT 25", conn)
    finally:
        conn.close()

    if held_count:
        st.warning(
            f"🔔 {held_count} bin(s) are currently held/awaiting a ShellSwap decision -- "
            "they won't show up in the sellable list below until the planner Approves or "
            "Rejects the proposed chain on the main dashboard.",
            icon="🔔",
        )

    st.subheader("Shelf / Bin Lookup")
    search = st.text_input("Search by bin_id, sku_id, or product description", "")
    view_df = bins_df
    if search.strip():
        q = search.strip().lower()
        view_df = bins_df[
            bins_df["bin_id"].str.lower().str.contains(q, regex=False)
            | bins_df["sku_id"].str.lower().str.contains(q, regex=False)
            | bins_df["description"].str.lower().str.contains(q, regex=False)
        ]
    st.dataframe(view_df, use_container_width=True, hide_index=True, height=400)
    st.caption(f"Showing all {len(view_df)} occupied, unblocked bins -- scroll within the table above.")

    st.divider()
    st.subheader("Record a Sale (Dispense Last Unit from a Bin)")
    st.caption(
        "This demo's data model is bin-level, not quantity-level: each bin represents one "
        "fully-stocked slot, so 'selling' from it dispenses the last unit and empties the "
        "bin -- exactly what a real POS/WMS does the moment a slot's tracked quantity "
        "hits zero."
    )
    col1, col2 = st.columns([3, 1])
    with col1:
        bin_options = view_df["bin_id"].tolist()
        bin_choice = st.selectbox("Bin to sell from", options=bin_options) if bin_options else None
    with col2:
        sold_by = st.text_input("Cashier / Staff ID", value="POS-1")

    if st.button("💳 Record Sale & Empty This Bin", type="primary", disabled=bin_choice is None):
        conn = get_connection(DEFAULT_DB_PATH)
        try:
            row = conn.execute("SELECT sku_id FROM bins WHERE bin_id = ?", (bin_choice,)).fetchone()
            sku_id = row["sku_id"]
            desc_row = conn.execute("SELECT description FROM skus WHERE sku_id = ?", (sku_id,)).fetchone()
            description = desc_row["description"] if desc_row else ""
            hold_vacancy_bin(conn, bin_choice, force_empty_if_occupied=True)
            conn.execute(
                "INSERT INTO sales_log (timestamp, bin_id, sku_id, description, sold_by) VALUES (?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    bin_choice,
                    sku_id,
                    description,
                    sold_by.strip() or "POS-1",
                ),
            )
            conn.commit()
        finally:
            conn.close()
        st.success(
            f"Sale recorded: `{sku_id}` ({description[:40]}) sold from `{bin_choice}`. "
            "The bin is now empty and flagged 'held' in the shared database -- switch to "
            "the ShellSwap Planner Dashboard and click **Check for New Vacancies** on Tab 1."
        )
        st.rerun()

    st.divider()
    st.subheader("Recent Sales (`sales_log` table)")
    if sales_df.empty:
        st.caption("No sales recorded yet.")
    else:
        st.dataframe(sales_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
