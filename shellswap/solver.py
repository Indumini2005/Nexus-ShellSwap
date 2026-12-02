"""Deterministic bounded vacancy-chain solver (depth k <= 5)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from shellswap.rules_config import RuleConfig
from shellswap.validator import (
    MAX_CHAIN_DEPTH,
    SwapMove,
    ValidationResult,
    validate_chain,
    validate_single_move,
)

DEFAULT_MOVE_COST_M = 20.0
MIN_EXEC_MIN_PER_MOVE = 4.0
FAST_MOVER_SHARE = 0.20


@dataclass
class RelocationProposal:
    """A single-move proposal to relocate an OCCUPIED bin's current SKU to an empty bin.

    Distinct from ProposedChain/solve_vacancy_chain: this never discards the bin's
    existing occupant. It is used by Tab 1's 'Relocate Item to Another Bin' action,
    which (unlike 'Hold & Propose Chain') does not simulate a dispatch/sale."""

    sku_id: str
    from_bin: str
    to_bin: str
    d_old_m: float
    d_new_m: float
    expected_picks: float
    is_fast_mover: bool
    is_demotion: bool
    validation: ValidationResult

    @property
    def delta_d_m(self) -> float:
        return round(self.expected_picks * (self.d_old_m - self.d_new_m), 3)


def fast_mover_sku_set(predicted_picks: Mapping[str, float], share: float = FAST_MOVER_SHARE) -> set[str]:
    """Return the top `share` fraction of SKUs by predicted pick rate (ties broken by sku_id).

    Mirrors the same top-20% convention warehouse_gen.py uses for Day-0 slotting (there
    based on 90-day historical picks; here based on the live forecaster's predictions)."""
    if not predicted_picks:
        return set()
    ranked = sorted(predicted_picks.items(), key=lambda kv: (-kv[1], kv[0]))
    top_k = max(1, int(round(share * len(ranked))))
    return {sku_id for sku_id, _ in ranked[:top_k]}


def find_relocation_target(
    sku_id: str,
    source_bin_id: str,
    bins_by_id: Mapping[str, Mapping[str, Any]],
    skus_by_id: Mapping[str, Mapping[str, Any]],
    predicted_picks: Mapping[str, float],
    *,
    fast_mover_skus: set[str] | None = None,
    blocked_aisles: set[int] | None = None,
    rule_config: RuleConfig | None = None,
) -> Optional[RelocationProposal]:
    """Find the best valid EMPTY bin to relocate `sku_id` out of `source_bin_id`.

    Does not cascade through occupied bins -- only considers bins already `empty`
    and unblocked. For a fast mover, prefers a destination no farther from dispatch
    than the source (no demotion); falls back to the nearest valid bin overall and
    flags `is_demotion=True` if only a farther one exists. For a slow mover, simply
    picks the nearest valid bin. Returns None if no valid empty bin exists at all.
    """
    blocked_aisles = blocked_aisles or set()
    source_bin = bins_by_id[source_bin_id]
    sku = skus_by_id[sku_id]
    fast_movers = fast_mover_skus if fast_mover_skus is not None else fast_mover_sku_set(predicted_picks)
    is_fast = sku_id in fast_movers
    src_dist = float(source_bin["distance_m"])

    candidates: list[tuple[float, dict[str, Any], ValidationResult]] = []
    for b in bins_by_id.values():
        if b["status"] != "empty":
            continue
        if int(b.get("is_blocked", 0)) == 1 or int(b["aisle"]) in blocked_aisles:
            continue
        res = validate_single_move(
            sku=sku,
            src_bin=source_bin,
            dest_bin=b,
            allow_dest_statuses=("empty",),
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
        )
        if res.is_valid:
            candidates.append((float(b["distance_m"]), dict(b), res))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]["bin_id"]))

    chosen_dist, chosen_bin, chosen_val = candidates[0]
    # is_demotion only means anything for fast movers (per spec: only fast movers get a
    # "moved farther from dispatch" warning) -- a slow mover landing farther away is routine
    # and not flagged.
    is_demotion = False
    if is_fast:
        non_demoting = [c for c in candidates if c[0] <= src_dist]
        if non_demoting:
            chosen_dist, chosen_bin, chosen_val = non_demoting[0]
        else:
            is_demotion = True

    return RelocationProposal(
        sku_id=sku_id,
        from_bin=source_bin_id,
        to_bin=chosen_bin["bin_id"],
        d_old_m=src_dist,
        d_new_m=chosen_dist,
        expected_picks=float(predicted_picks.get(sku_id, 0.0)),
        is_fast_mover=is_fast,
        is_demotion=is_demotion,
        validation=chosen_val,
    )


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
    rule_config: RuleConfig | None = None,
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
                rule_config=rule_config,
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
                    rule_config=rule_config,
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
                    rule_config=rule_config,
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


@dataclass
class RelocationChainProposal:
    """Tab 1's full 'Relocate Item to Another Bin' proposal for an OCCUPIED bin.

    Unlike 'Hold & Propose Chain', the selected bin's current occupant is never
    discarded. This pairs two independently-validated parts:

    1. `backfill_chain` -- the ordinary profitable vacancy chain (bounded, distance-
       optimizing, fully rule-checked) found by treating the selected bin as if it
       were already vacant, exactly like any other vacancy. `None` if no profitable
       cascade exists ("no chain" is still a valid, honestly-reported outcome here).
    2. Wherever the selected bin's original occupant ends up (`relocated_to_bin`) --
       preferably the backfill chain's own final vacated bin (so nothing extra sits
       empty), falling back to the nearest other valid empty bin if that hinge bin
       isn't a fit, or if there is no backfill chain at all.
    """

    source_bin: str
    relocated_sku_id: str
    backfill_chain: Optional[ProposedChain]
    relocated_to_bin: str
    relocated_d_old_m: float
    relocated_d_new_m: float
    relocated_expected_picks: float
    is_fast_mover: bool
    is_demotion: bool
    relocation_validation: ValidationResult

    @property
    def relocated_delta_d_m(self) -> float:
        return round(self.relocated_expected_picks * (self.relocated_d_old_m - self.relocated_d_new_m), 3)

    @property
    def total_moves(self) -> int:
        return (len(self.backfill_chain.moves) if self.backfill_chain else 0) + 1

    @property
    def net_delta_d_m(self) -> float:
        chain_delta = self.backfill_chain.net_delta_d_m if self.backfill_chain else 0.0
        return round(chain_delta + self.relocated_delta_d_m, 2)


def solve_relocation_chain(
    source_bin_id: str,
    bins_by_id: Mapping[str, Mapping[str, Any]],
    skus_by_id: Mapping[str, Mapping[str, Any]],
    predicted_picks: Mapping[str, float],
    *,
    fast_mover_skus: set[str] | None = None,
    move_cost_per_move_m: float = DEFAULT_MOVE_COST_M,
    blocked_aisles: set[int] | None = None,
    rule_config: RuleConfig | None = None,
) -> Optional[RelocationChainProposal]:
    """Find a full relocation proposal for an OCCUPIED bin: a profitable backfill chain
    (if any) plus a guaranteed landing spot for the bin's current occupant.

    Returns None only if the occupant has nowhere valid to go at all -- in that case no
    proposal is offered, rather than one that would discard the item.
    """
    source_bin = bins_by_id[source_bin_id]
    if source_bin["status"] != "occupied":
        raise ValueError(f"{source_bin_id} is not occupied -- nothing to relocate.")

    sku_id = source_bin["sku_id"]
    sku = skus_by_id[sku_id]
    max_moves = rule_config.max_chain_depth if rule_config else MAX_CHAIN_DEPTH

    # Pretend the selected bin is already vacant so the ordinary profitable-chain
    # search can run on it exactly like any other vacancy -- this is the "whole chain
    # of relocations, profitable by walking distance" the backfill represents.
    simulated_bins: dict[str, Mapping[str, Any]] = dict(bins_by_id)
    simulated_bins[source_bin_id] = {**source_bin, "status": "empty", "sku_id": None}

    backfill_chain = solve_vacancy_chain(
        source_bin_id,
        bins_by_id=simulated_bins,
        skus_by_id=skus_by_id,
        predicted_picks=predicted_picks,
        move_cost_per_move_m=move_cost_per_move_m,
        blocked_aisles=blocked_aisles,
        rule_config=rule_config,
        max_moves=max_moves,
    )

    fast_movers = fast_mover_skus if fast_mover_skus is not None else fast_mover_sku_set(predicted_picks)
    is_fast = sku_id in fast_movers
    src_dist = float(source_bin["distance_m"])

    landing_bin_id: Optional[str] = None
    landing_val: Optional[ValidationResult] = None

    if backfill_chain is not None:
        # The chain's last move permanently vacates its source bin -- try landing the
        # relocated item there first, so nothing extra is left empty. Validated against
        # that bin's state AFTER the chain commits (empty), not its current live state.
        hinge_id = backfill_chain.moves[-1].from_bin
        hinge_simulated_empty = {**bins_by_id[hinge_id], "status": "empty", "sku_id": None}
        res = validate_single_move(
            sku=sku,
            src_bin=source_bin,
            dest_bin=hinge_simulated_empty,
            allow_dest_statuses=("empty",),
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
        )
        if res.is_valid:
            landing_bin_id = hinge_id
            landing_val = res

    if landing_bin_id is None:
        # No backfill chain, or its hinge bin isn't a fit for this SKU (e.g. wrong temp
        # zone) -- fall back to the nearest other currently-empty bin. A vacancy chain
        # only ever pulls from bins that started occupied, so any pre-existing empty
        # bin found here is guaranteed untouched by backfill_chain.
        fallback = find_relocation_target(
            sku_id,
            source_bin_id,
            bins_by_id=bins_by_id,
            skus_by_id=skus_by_id,
            predicted_picks=predicted_picks,
            fast_mover_skus=fast_movers,
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
        )
        if fallback is None:
            return None  # nowhere valid to put the item -- never discard it
        landing_bin_id = fallback.to_bin
        landing_val = fallback.validation

    landing_dist = float(bins_by_id[landing_bin_id]["distance_m"])
    is_demotion = is_fast and landing_dist > src_dist

    return RelocationChainProposal(
        source_bin=source_bin_id,
        relocated_sku_id=sku_id,
        backfill_chain=backfill_chain,
        relocated_to_bin=landing_bin_id,
        relocated_d_old_m=src_dist,
        relocated_d_new_m=landing_dist,
        relocated_expected_picks=float(predicted_picks.get(sku_id, 0.0)),
        is_fast_mover=is_fast,
        is_demotion=is_demotion,
        relocation_validation=landing_val,
    )
