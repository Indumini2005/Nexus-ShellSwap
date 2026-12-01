"""Deterministic bounded vacancy-chain solver (depth k <= 5)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from shellswap.validator import (
    MAX_CHAIN_DEPTH,
    SwapMove,
    ValidationResult,
    validate_chain,
    validate_single_move,
)

DEFAULT_MOVE_COST_M = 20.0
MIN_EXEC_MIN_PER_MOVE = 4.0


@dataclass
class ProposedChain:
    """A fully validated, net-positive vacancy chain ready for planner review."""

    vacancy_bin_id: str
    moves: list[SwapMove]
    net_delta_d_m: float
    move_cost_m: float
    net_objective_m: float
    estimated_exec_minutes: float
    validation: ValidationResult
    plain_summary: str

    def to_chain_json(self) -> str:
        return json.dumps(
            [
                {
                    "step": m.step,
                    "sku_id": m.sku_id,
                    "from_bin": m.from_bin,
                    "to_bin": m.to_bin,
                    "expected_picks": round(m.expected_picks, 4),
                    "d_old_m": m.d_old_m,
                    "d_new_m": m.d_new_m,
                    "benefit_m_per_day": m.benefit_m_per_day,
                }
                for m in self.moves
            ]
        )


def _format_plain_summary(
    vacancy_bin_id: str,
    moves: list[SwapMove],
    net_delta_d_m: float,
    move_cost_m: float,
    est_minutes: float,
    sku_descriptions: Mapping[str, str] | None = None,
) -> str:
    parts = []
    for m in moves:
        desc = (
            f" ({sku_descriptions[m.sku_id][:24]})"
            if sku_descriptions and m.sku_id in sku_descriptions
            else ""
        )
        direction = "closer" if m.d_new_m < m.d_old_m else "demoted"
        parts.append(
            f"Step {m.step}: {m.sku_id}{desc} {m.from_bin} -> {m.to_bin} "
            f"({direction}, {m.benefit_m_per_day:+.1f} m/day)"
        )
    return (
        f"Vacancy at {vacancy_bin_id} triggers a {len(moves)}-move chain "
        f"(~{est_minutes:.0f} min). Net travel saved: {net_delta_d_m:+.1f} m/day "
        f"(move-effort cost: {move_cost_m:.1f} m/day). "
        + " | ".join(parts)
    )


def solve_vacancy_chain(
    vacancy_bin_id: str,
    bins_by_id: Mapping[str, Mapping[str, Any]],
    skus_by_id: Mapping[str, Mapping[str, Any]],
    predicted_picks: Mapping[str, float],
    *,
    min_moves: int = 2,
    max_moves: int = MAX_CHAIN_DEPTH,
    move_cost_per_move_m: float = DEFAULT_MOVE_COST_M,
    blocked_aisles: set[int] | None = None,
    top_upgrade_branch: int = 12,
    top_demote_branch: int = 10,
    excluded_bins: set[str] | None = None,
) -> Optional[ProposedChain]:
    """Find the highest net-benefit rule-checked vacancy chain (2 <= k <= 5) starting at vacancy_bin_id.

    Returns None ("no chain") if no valid chain yields positive net benefit above move cost.

    excluded_bins: bins the DFS may never use as a move source. Pass the previous chain's
    from_bin set here to force a genuinely different chain -- this is what powers the
    planner's "Suggest another set of moves" action: it does not just re-run the same
    search, it re-searches with the previously offered sources permanently off the table.
    """
    blocked_aisles = blocked_aisles or set()
    if vacancy_bin_id not in bins_by_id:
        raise ValueError(f"Unknown vacancy bin: {vacancy_bin_id}")

    root_bin = bins_by_id[vacancy_bin_id]
    if root_bin["status"] not in ("empty", "held"):
        raise ValueError(
            f"Vacancy bin {vacancy_bin_id} must be 'empty' or 'held', got '{root_bin['status']}'."
        )
    if int(root_bin.get("is_blocked", 0)) == 1 or int(root_bin["aisle"]) in blocked_aisles:
        return None

    # Pre-index occupied, unblocked candidate bins for fast deterministic expansion
    occupied_bins = [
        b
        for b in bins_by_id.values()
        if b["status"] == "occupied"
        and int(b.get("is_blocked", 0)) == 0
        and int(b["aisle"]) not in blocked_aisles
        and b.get("sku_id") in skus_by_id
    ]
    if not occupied_bins:
        return None

    # Pre-compute each occupied bin's predicted pick rate
    bin_picks: dict[str, float] = {
        b["bin_id"]: float(predicted_picks.get(b["sku_id"], 0.0)) for b in occupied_bins
    }

    # Bucket pools by temp_zone so DFS never scans incompatible temperature zones
    upgrade_by_temp: dict[str, list[dict[str, Any]]] = {"ambient": [], "chilled": [], "frozen": []}
    demote_by_temp: dict[str, list[dict[str, Any]]] = {"ambient": [], "chilled": [], "frozen": []}

    for b in occupied_bins:
        tz = str(b["temp_zone"])
        upgrade_by_temp.setdefault(tz, []).append(b)
        if b["zone"] in ("A", "B"):
            demote_by_temp.setdefault(tz, []).append(b)

    for tz in upgrade_by_temp:
        upgrade_by_temp[tz].sort(
            key=lambda b: (-bin_picks[b["bin_id"]], -float(b["distance_m"]), b["bin_id"])
        )
    for tz in demote_by_temp:
        demote_by_temp[tz].sort(
            key=lambda b: (bin_picks[b["bin_id"]], float(b["distance_m"]), b["bin_id"])
        )

    all_top_pick = max(bin_picks.values(), default=0.0)

    best_score = 0.0
    best_moves: Optional[list[SwapMove]] = None
    best_validation: Optional[ValidationResult] = None

    # Mutable state tracked during bounded DFS (restored on backtrack). Seeding this with
    # excluded_bins means those bins are never offered as a move source in this search.
    used_src_bins: set[str] = set(excluded_bins or ())

    def candidate_sources_for(target_bin: Mapping[str, Any], depth: int) -> list[tuple[float, dict[str, Any]]]:
        """Generate ordered, rule-compliant candidate source bins to fill target_bin."""
        t_dist = float(target_bin["distance_m"])
        t_zone = str(target_bin["zone"])
        t_temp = str(target_bin["temp_zone"])
        seen: set[str] = set()
        scored: list[tuple[float, dict[str, Any]]] = []

        # 1. Upgrades: farther bins in same temp_zone holding higher-pick SKUs
        upgrades_added = 0
        scanned = 0
        for b in upgrade_by_temp.get(t_temp, ()):
            bid = b["bin_id"]
            if bid in used_src_bins or bid == target_bin["bin_id"]:
                continue
            if float(b["distance_m"]) <= t_dist + 0.5:
                continue
            scanned += 1
            if scanned > 400:
                break
            sku = skus_by_id[b["sku_id"]]
            res = validate_single_move(
                sku=sku,
                src_bin=b,
                dest_bin=target_bin,
                allow_dest_statuses=("empty", "held", "occupied"),
                blocked_aisles=blocked_aisles,
            )
            if res.is_valid:
                gain = bin_picks[bid] * (float(b["distance_m"]) - t_dist)
                zone_bonus = 25.0 if t_zone == "A" and b["zone"] != "A" else 0.0
                scored.append((gain + zone_bonus, b))
                seen.add(bid)
                upgrades_added += 1
                if upgrades_added >= top_upgrade_branch:
                    break

        # 2. Hermit-crab demotion opener (when target is in B, C, or D, opening a prime
        #    Zone A slot for high-velocity upgrades in subsequent steps!)
        demotes: list[tuple[float, dict[str, Any]]] = []
        if depth <= 2 and t_zone in ("B", "C", "D"):
            demotes_added = 0
            for b in demote_by_temp.get(t_temp, ()):
                bid = b["bin_id"]
                if bid in used_src_bins or bid in seen or bid == target_bin["bin_id"]:
                    continue
                if (t_zone == "B" or depth >= 2) and b["zone"] != "A":
                    continue
                if float(b["distance_m"]) >= t_dist:
                    continue
                sku = skus_by_id[b["sku_id"]]
                res = validate_single_move(
                    sku=sku,
                    src_bin=b,
                    dest_bin=target_bin,
                    allow_dest_statuses=("empty", "held", "occupied"),
                    blocked_aisles=blocked_aisles,
                )
                if res.is_valid:
                    immediate_loss = bin_picks[bid] * (float(b["distance_m"]) - t_dist)
                    heuristic = immediate_loss + (200.0 if b["zone"] == "A" else 0.0)
                    demotes.append((heuristic, b))
                    seen.add(bid)
                    demotes_added += 1
                    if demotes_added >= top_demote_branch:
                        break

        scored.sort(key=lambda item: (-item[0], item[1]["bin_id"]))
        demotes.sort(key=lambda item: (-item[0], item[1]["bin_id"]))
        # Ensure Zone A demotion openers aren't starved by local C<-D upgrades
        if demotes and scored:
            interleaved = demotes[:3] + scored[:3] + demotes[3:] + scored[3:]
            return interleaved
        return demotes if demotes else scored

    def dfs(
        curr_target_bin: Mapping[str, Any],
        path: list[SwapMove],
        running_delta_d: float,
    ) -> None:
        nonlocal best_score, best_moves, best_validation

        depth = len(path)
        if depth >= min_moves:
            move_cost = depth * move_cost_per_move_m
            net_obj = running_delta_d - move_cost
            if net_obj > best_score:
                val = validate_chain(
                    path,
                    bins_by_id=bins_by_id,
                    skus_by_id=skus_by_id,
                    vacancy_bin_id=vacancy_bin_id,
                    min_moves=min_moves,
                    max_moves=max_moves,
                    blocked_aisles=blocked_aisles,
                )
                if val.is_valid:
                    best_score = net_obj
                    best_moves = list(path)
                    best_validation = val

        if depth >= max_moves:
            return

        # Optimistic upper bound pruning
        max_remaining = max_moves - depth
        optimistic_bound = running_delta_d + max_remaining * all_top_pick * 120.0 - (depth + 1) * move_cost_per_move_m
        if best_moves is not None and optimistic_bound <= best_score:
            return

        # Keep branching bounded so each vacancy solves in milliseconds across 5,000 bins
        branch_cap = 5 if depth == 0 else (4 if depth == 1 else (2 if depth == 2 else 1))
        candidates = candidate_sources_for(curr_target_bin, depth)[:branch_cap]

        for _, src_bin in candidates:
            src_id = src_bin["bin_id"]
            sku_id = src_bin["sku_id"]
            picks = bin_picks[src_id]
            d_old = float(src_bin["distance_m"])
            d_new = float(curr_target_bin["distance_m"])
            move = SwapMove(
                step=depth + 1,
                sku_id=sku_id,
                from_bin=src_id,
                to_bin=curr_target_bin["bin_id"],
                expected_picks=picks,
                d_old_m=d_old,
                d_new_m=d_new,
            )

            used_src_bins.add(src_id)
            path.append(move)
            dfs(src_bin, path, running_delta_d + picks * (d_old - d_new))
            path.pop()
            used_src_bins.remove(src_id)

    dfs(root_bin, [], 0.0)

    if best_moves is None or best_validation is None:
        return None

    net_delta_d = round(sum(m.expected_picks * (m.d_old_m - m.d_new_m) for m in best_moves), 2)
    move_cost = round(len(best_moves) * move_cost_per_move_m, 2)
    net_obj = round(net_delta_d - move_cost, 2)
    if net_obj <= 0:
        return None

    est_minutes = round(len(best_moves) * MIN_EXEC_MIN_PER_MOVE, 1)
    sku_descs = {
        sid: str(skus_by_id[sid].get("description", ""))
        for sid in {m.sku_id for m in best_moves}
    }
    summary = _format_plain_summary(
        vacancy_bin_id=vacancy_bin_id,
        moves=best_moves,
        net_delta_d_m=net_delta_d,
        move_cost_m=move_cost,
        est_minutes=est_minutes,
        sku_descriptions=sku_descs,
    )

    return ProposedChain(
        vacancy_bin_id=vacancy_bin_id,
        moves=best_moves,
        net_delta_d_m=net_delta_d,
        move_cost_m=move_cost,
        net_objective_m=net_obj,
        estimated_exec_minutes=est_minutes,
        validation=best_validation,
        plain_summary=summary,
    )
