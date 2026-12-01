"""Five precoded, step-by-step 'live shift' scenarios for Tab 5 of the dashboard.

Unlike the 3 scenarios in `scenarios.py` (which exist to *prove* correctness on a single
triggered vacancy each, each on its own throwaway DB clone), these exist to *demonstrate the
real trigger model*: a bin empties on ordinary dispatch at a scripted step, ShellSwap detects
it and pushes a proposed chain onto the dashboard automatically, and the planner still has to
Approve / Reject / ask for an alternative before anything is written. These run on the same
shared warehouse database as Tab 1 (reset to Day-0 when a scenario starts), so every decision
is immediately visible in Tab 1's KPI strip and Tab 4's audit log.
"""

from __future__ import annotations

import sqlite3
from typing import Any

SCENARIOS: dict[int, dict[str, Any]] = {
    1: {
        "name": "Quiet Morning Shift",
        "total_steps": 10,
        # step -> zone that empties at that step
        "vacancies": {5: "B"},
    },
    2: {
        "name": "Morning Rush (Back-to-Back Zone D)",
        "total_steps": 10,
        "vacancies": {2: "D", 5: "D"},
    },
    3: {
        "name": "Multi-Zone Afternoon",
        "total_steps": 12,
        "vacancies": {3: "C", 7: "B", 10: "D"},
    },
    4: {
        "name": "December Peak Surge",
        "total_steps": 10,
        "vacancies": {2: "D", 4: "D", 6: "C", 8: "D"},
    },
    5: {
        "name": "Zone A Pressure Test",
        "total_steps": 8,
        "vacancies": {2: "B", 4: "A", 6: "C"},
    },
}


def pick_deterministic_vacancy_bin(conn: sqlite3.Connection, zone: str) -> str | None:
    """Deterministic, reproducible bin choice: the lowest bin_id in `zone` that is
    currently occupied and not blocked.

    Picking by bin_id rather than by SKU velocity is deliberate: in the real system a bin
    empties because *whatever is in it* got dispatched, regardless of that SKU's speed --
    the model's job is to judge what should move IN, not to pick which bin empties. This
    also guarantees every run of a scenario empties the same bins in the same order, so
    the scenario is as repeatable as the 3 reviewer scenarios in Tab 3.
    """
    row = conn.execute(
        "SELECT bin_id FROM bins WHERE zone = ? AND status = 'occupied' AND is_blocked = 0 "
        "ORDER BY bin_id ASC LIMIT 1",
        (zone,),
    ).fetchone()
    return row["bin_id"] if row else None
