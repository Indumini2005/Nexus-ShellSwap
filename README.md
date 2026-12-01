# ShellSwap — A Vacancy-Chain Re-slotting Agent for Space-Constrained Urban Warehouses

**NEXUS 2026 Ideathon · Round 2 Prototype · Team Heights (University of Moratuwa)**

ShellSwap tackles **slotting drift** in cramped mid-sized urban distribution warehouses (~8,000 m², ~4,000 SKUs, ~88% occupied). Whenever a storage bin empties during daily dispatch, ShellSwap places a temporary `"held"` lock on it and proposes a short, rule-checked cascade of **2 to 5 bin swaps** (`k ≤ 5`) to bring high-demand items closer to dispatch — leaving final **Approve / Reject** authority to the Shift Warehouse Planner before any inventory record changes.

---

## Architecture (7-Stage Pipeline)

1. **SQLite + CSV Mirror** (`shellswap/db.py`, `shellswap/warehouse_gen.py`): 5,000 storage bins (`50 aisles × 25 racks × 4 levels`), 4,000 SKUs, 120 days of demand history, and CSV export/import interoperability.
2. **Vacancy Event & Hold** (`shellswap/gate.py`): Emptied bin is flagged `"held"` so inbound putaway does not claim it mid-planning.
3. **Fast-Mover Demand Model** (`shellswap/forecaster.py`): `scikit-learn` `GradientBoostingRegressor` trained on recent pick rates (`7d/14d/30d/60d`), trend, and calendar seasonality, benchmarked transparently against a 14-day moving-average baseline.
4. **Deterministic Bounded Chain Solver** (`shellswap/solver.py`): Depth-limited search (`2 ≤ k ≤ 5`) starting at the vacancy, maximizing daily travel savings $\Delta D$ minus move-effort cost (or returning `"no chain"` when no net-positive cascade exists).
5. **Deterministic Rule Validator** (`shellswap/validator.py`): Pure conditional Python rules (zero ML) enforcing weight limits, temperature zones (`ambient`/`chilled`/`frozen`), location size classes (`S`/`M`/`L`), expiry-order/FEFO protection, and blocked aisles.
6. **Streamlit Shift Planner Dashboard** (`app.py`): Plain-language chain summary, metres saved, move cost, warnings, 30-day KPI replay charts, and the 3 runnable reviewer scenarios.
7. **Human-Gated Commit** (`shellswap/gate.py`): Clicking **Approve** re-verifies live bin states, commits all moves in one SQLite transaction, and appends to `audit_log`; clicking **Reject** leaves bin assignments untouched.

---

## Data Honesty Statement

- **Real Demand & Seasonality**: Daily SKU pick counts and pre-Christmas surge come from **Online Retail II** (Chen, 2012, UCI Machine Learning Repository, CC BY 4.0).
- **Synthetic Warehouse Attributes**: Floorplan geometry (5,000 bins, 500-bin Zone A), Day-0 slotting drift (~55% Zone A fast-mover share), pallet weights, temperature zones, size classes, and expiry days are deterministically generated from a seed (`seed=42`).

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

To run the automated test suite:
```bash
pytest -v
```

---

## Three Repeatable Reviewer Scenarios (Tab 3 in Dashboard)

1. **Seasonal Surge**: Triggers a December-peak vacancy and generates a valid 3–5 move chain showing exact metres/day saved and move-effort cost.
2. **Constraint Safety**: Injects a high-demand `frozen` SKU and blocks an entire aisle; verifies that unsafe moves are rejected and any proposed chain respects both constraints.
3. **Human Gate**: Verifies **Reject** leaves all SKU-to-bin assignments unchanged and **Approve** commits atomically and records an `audit_log` entry.
