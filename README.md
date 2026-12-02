# ShellSwap — A Vacancy-Chain Re-slotting Agent for Space-Constrained Urban Warehouses

**NEXUS 2026 Ideathon · Round 2 Prototype · Team Heights (University of Moratuwa)**

ShellSwap tackles **slotting drift** in cramped mid-sized urban distribution warehouses (~8,000 m², ~4,000 SKUs, ~88% occupied). Whenever a storage bin empties during daily dispatch, ShellSwap places a temporary `"held"` lock on it and proposes a short, rule-checked cascade of **2 to 5 bin swaps** (`k ≤ 5`) to bring high-demand items closer to dispatch — leaving final **Approve / Reject** authority to the Shift Warehouse Planner before any inventory record changes.

---

## Architecture

### The pipeline (every proposed chain goes through all of this)

| # | Stage | Component | Type |
|---|-------|-----------|------|
| 1 | Data | `shellswap/db.py`, `shellswap/warehouse_gen.py` — 5,000 bins (`50 aisles × 25 racks × 4 levels`), 4,000 SKUs, 120 days of demand history, SQLite + CSV mirror | Data |
| 2 | Vacancy trigger | `shellswap/gate.py::hold_vacancy_bin` — emptied bin flagged `'held'` so inbound putaway can't claim it mid-planning | Rule |
| 3 | Demand model | `shellswap/forecaster.py` — `scikit-learn` `GradientBoostingRegressor` on recent pick rates (7d/14d/30d/60d), trend, and calendar seasonality; benchmarked against a 14-day moving-average baseline | Machine learning |
| 4 | Chain solver | `shellswap/solver.py` — depth-limited DFS (`2 ≤ k ≤ 5`) from the vacancy, maximizing net daily travel saved (`ΔD`) minus move-effort cost; returns `None` ("no chain") when nothing clears the cost | Optimisation |
| 5 | Rule validator | `shellswap/validator.py` — pure conditional Python (zero ML): weight limits, temperature zones (`ambient`/`chilled`/`frozen`), size classes (`S`/`M`/`L`), expiry-order/FEFO, blocked aisles | Deterministic code |
| 6 | Planner dashboard | `app.py` — chain preview, metres saved, warnings, KPI replay, reviewer scenarios | Human |
| 7 | Gated commit | `shellswap/gate.py::approve_chain` / `reject_chain` — **Approve** re-verifies live state, commits all moves in one SQLite transaction, appends to `audit_log`; **Reject** leaves bin assignments untouched | Gated write |

**Vacancy triggers are pluggable.** Any process that writes `status = 'held'` into the shared `bins` table counts as a trigger — Tab 1's manual dropdown, Tab 5's scripted playback, and the standalone **POS/Inventory app** (`pos_app.py`, see below) all produce the exact same event, and the solver/validator/gate pipeline downstream can't tell them apart.

### Two apps, one shared database

```
                         data/shellswap.db  (single SQLite file)
                      ┌───────────────────────────────┐
                      │ skus · bins · pick_history ·   │
                      │ audit_log · sales_log ·        │
                      │ sim_meta                       │
                      └───────────────┬───────────────┘
                     reads & writes   │   reads & writes
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
      app.py (port 8501)                          pos_app.py (port 8502)
      ShellSwap Planner Dashboard                  Inventory & Sales Desk (demo)
      · Tabs 1-5 (see below)                       · Stands in for a real POS/WMS
      · Solves, validates, gates every chain        · "Record Sale" = dispense the
      · Tab 1 also watches for bins held by           last unit from a bin -> calls
        anything OTHER than itself (a 🔔 banner        the same hold_vacancy_bin() and
        surfaces these as "externally-triggered        logs to sales_log
        vacancies") and proposes a chain on demand
```

This is deliberately **two separate Streamlit processes**, not one script simulating both sides — it demonstrates the proposal's core claim (Section 05: "A location becomes empty... ShellSwap detects it") with a genuinely external system, not a scripted stand-in. There is no push notification between the two processes (Streamlit has none); the planner has to click **📥 Check for New Vacancies** on Tab 1 to pick up a sale, which mirrors a real planner periodically checking their WMS.

### Dashboard tabs (`app.py`)

1. **Shift Planner Desk** — manual vacancy trigger (dropdown or exact `bin_id`), the proposed chain, Approve/Reject/Suggest-Another gate, and:
   - **🔔 Externally-triggered vacancy banner** — any bin held by something other than this dashboard (chiefly `pos_app.py`) shows up here with a one-click **Check for New Vacancies** action.
   - Selecting an already-*occupied* bin disables **Hold & Propose Chain** (which simulates a dispatch/sale and would discard that bin's item) and shows an in-app reminder that **↪ Relocate Item to Another Bin** is the only action available for it.
   - **↪ Relocate Item to Another Bin** — for an already-*occupied* bin: instead of simulating a dispatch/sale and discarding that bin's item, ShellSwap treats it as if it were already vacant and runs the ordinary profitable, rule-checked chain search on it (same economics, same `k ≤ 5` bound, same validator, as any other vacancy) to find a backfill — then guarantees the bin's *original* item a landing spot of its own, preferably the backfill chain's own emptied hinge bin so nothing extra sits idle, falling back to the nearest other valid empty bin if that hinge isn't a fit (or if no profitable backfill chain exists at all, in which case the item simply moves to the nearest valid empty bin). If the item truly has nowhere valid to go, no proposal is offered at all, rather than one that would discard it. A known fast-mover SKU's destination is flagged with an advisory "demotion" warning if it ends up farther from dispatch than where it started — the planner still decides whether to approve.
   - **📊 Why this chain?** — on-demand preview of the next-best alternative chain(s), computed by re-running the solver with the current chain's source bins excluded.
   - **🗺️ Chain floorplan** — small aisle/rack scatter plot showing exactly which bins the proposed chain touches and in which direction.
   - **🔍 Bin / SKU Glance** — search any `bin_id` or `sku_id` to see its live state (read straight from SQLite) plus every past Approve/Reject decision that ever touched it, however many approvals ago.
2. **30-Day KPI Replay** — ShellSwap vs. no-ShellSwap control on identical seeded data; Zone A fast-mover share, pick-travel reduction, planner effort, rule violations; model-vs-baseline comparison table; CSV export of the daily series; and a **second-seed overlay** to check the trend isn't a single-seed artifact.
3. **Reviewer Scenarios** — 4 runnable, repeatable scenarios (see below), each on an isolated DB clone.
4. **Floorplan & Audit Log** — zone occupancy summary, a **fast-mover slotting heatmap** (aisle × level, colored by % of occupied bins holding a top-20%-velocity SKU; dark grey = no occupied bins in that cell, not "0% fast-mover"), the full `audit_log`, and a **jump-to-glance** control that renders a chosen audit entry's bin inline (live state + history) without needing to switch tabs.
5. **Live Shift Playback** — 5 scripted, multi-step "shift" scenarios that trigger vacancies automatically at pre-set steps, on **its own isolated warehouse** (`data/shellswap_tab5.db`), separate from the shared `data/shellswap.db` that Tabs 1–4 and the POS app use. Starting or stepping through a scenario here never resets or disturbs that shared state.

---

## Data Honesty Statement

- **Real Demand & Seasonality**: Daily SKU pick counts and the pre-Christmas surge come from **Online Retail II** (Chen, 2012, UCI Machine Learning Repository, CC BY 4.0).
- **Synthetic Warehouse Attributes**: Floorplan geometry (5,000 bins, 500-bin Zone A), Day-0 slotting drift (~55% Zone A fast-mover share), pallet weights, temperature zones, size classes, and expiry days are deterministically generated from a seed (`seed=42`).
- **Sales/POS data** (`sales_log`, written by `pos_app.py`) is synthetic demo activity, not drawn from the Online Retail II dataset — it exists only to demonstrate the external-trigger pathway.
- **Forecaster benchmark, stated plainly**: the `GradientBoostingRegressor` does **not** beat the 14-day moving-average baseline on raw forecast error (MAE `0.2497` vs. `0.2445` — the simpler baseline is actually more accurate per-SKU). Its edge is narrower and different in kind: catching more of the genuinely fast-moving top-800 SKUs (recall `82.6%` vs. `81.5%`), which is what the solver actually needs to rank candidates for re-slotting. `data/processed/model_comparison.json` (`gbr_beats_ma_mae: false`) records this as-is — we report both numbers rather than only the one that favors the model.

---

## Project Structure

```
app.py                      Main ShellSwap Planner Dashboard (Streamlit, port 8501 by default)
pos_app.py                  Inventory & Sales Desk demo app (Streamlit, port 8502 by default)
                             -- shares data/shellswap.db with app.py; see "Two apps" above
setup_and_run.bat            One-command Windows setup + verification + optional UI launch
requirements.txt             Pinned/ranged dependencies

shellswap/
  data_loader.py             Downloads & preprocesses Online Retail II (Chen, 2012, CC BY 4.0)
  warehouse_gen.py           Seeded synthetic warehouse generator (bins, SKUs, Day-0 drift)
  db.py                      SQLite schema (skus, bins, pick_history, audit_log, sales_log,
                              sim_meta) + CSV mirror export/import; DEFAULT_DB_PATH (shared)
                              and TAB5_DB_PATH (Tab 5's isolated playback warehouse)
  rules_config.py             Planner-tunable safety-rule thresholds (RuleConfig), persisted
                              in sim_meta -- defaults match the original hard-coded values
  forecaster.py               Fast-mover demand model (GBR vs. moving-average baseline)
  solver.py                  Deterministic bounded vacancy-chain solver (k <= 5); also
                              solve_relocation_chain / find_relocation_target for
                              Tab 1's "Relocate Item to Another Bin" action
  validator.py                Deterministic safety rule validator (zero ML)
  gate.py                    Human-approval gate: hold / release / approve / reject,
                              approve_relocation_chain / reject_relocation_chain,
                              with live-state re-verification at commit time
  simulation.py               30-day ShellSwap-vs-control replay simulation
  scenarios.py                4 repeatable reviewer scenarios (Tab 3), each on a DB clone
  day_scenarios.py             5 scripted multi-step "live shift" scenarios (Tab 5)

scripts/
  setup_and_run.py            Bootstraps the DB, runs the 30-day replay + all 4 scenarios,
                               optionally launches the dashboard

tests/                       pytest suite covering the forecaster, validator, solver, gate,
                              warehouse generator, replay, all 4 reviewer scenarios,
                              rule-config thresholds, and both relocation flows

data/
  raw/                        Downloaded Online Retail II source data
  processed/                  Cached demand panel, replay report, model comparison JSON,
                               and the 4 scenarios' isolated DB clones
  shellswap.db                 The live, shared SQLite warehouse (created on first run)
  processed/mirror/            CSV mirror of every core table, kept in sync on every commit
```

---

## One-Command Setup & Run

### Windows (PowerShell / CMD)
```bat
setup_and_run.bat
```

### Manual / Cross-Platform Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/setup_and_run.py --seed 42 --launch-ui
```

### Running both apps together (to demo the POS/Inventory trigger)

Open two terminals:

```bash
# Terminal 1 -- the main dashboard
streamlit run app.py --server.port 8501

# Terminal 2 -- the POS/Inventory demo app (shares the same data/shellswap.db)
streamlit run pos_app.py --server.port 8502
```

Then: record a sale in the `8502` tab -> switch to the `8501` tab, Tab 1, and click **📥 Check for New Vacancies** under the 🔔 banner -> review and Approve/Reject exactly as with any manually-triggered chain.

To run the automated test suite:
```bash
pytest -v
```

---

## Four Repeatable Reviewer Scenarios (Tab 3 in Dashboard)

1. **Seasonal Surge**: Triggers a December-peak vacancy and generates a valid 3–5 move chain showing exact metres/day saved and move-effort cost.
2. **Constraint Safety**: Injects a high-demand `frozen` SKU and blocks an entire aisle; verifies that unsafe moves are rejected and any proposed chain respects both constraints.
3. **Human Gate**: Verifies **Reject** leaves all SKU-to-bin assignments unchanged and **Approve** commits atomically and records an `audit_log` entry.
4. **No Chain Is a Valid Output**: Sets the move-effort cost far beyond any realistic travel saving and verifies the solver correctly returns `None` rather than forcing through an unprofitable chain — proving "no chain" is a deliberate, tested output, not a missing case.
