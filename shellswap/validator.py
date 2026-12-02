"""Deterministic warehouse safety rule validator (zero ML, pure conditional rules)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from shellswap.rules_config import DEFAULT_RULE_CONFIG, RuleConfig
from shellswap.warehouse_gen import SIZE_RANK

URGENT_EXPIRY_DAYS = DEFAULT_RULE_CONFIG.urgent_expiry_days
PERISHABLE_HIGH_RACK_EXPIRY_DAYS = DEFAULT_RULE_CONFIG.perishable_high_rack_expiry_days
MAX_CHAIN_DEPTH = DEFAULT_RULE_CONFIG.max_chain_depth


@dataclass(frozen=True)
class SwapMove:
    """A single pallet relocation in a vacancy chain."""

    step: int
    sku_id: str
    from_bin: str
    to_bin: str
    expected_picks: float
    d_old_m: float
    d_new_m: float

    @property
    def benefit_m_per_day(self) -> float:
        return round(self.expected_picks * (self.d_old_m - self.d_new_m), 3)


@dataclass
class ValidationResult:
    """Outcome of validating a single move or full chain."""

    is_valid: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_single_move(
    sku: Mapping[str, Any],
    src_bin: Mapping[str, Any],
    dest_bin: Mapping[str, Any],
    *,
    allow_dest_statuses: tuple[str, ...] = ("empty", "held"),
    blocked_aisles: set[int] | None = None,
    rule_config: RuleConfig | None = None,
) -> ValidationResult:
    """Run all hard safety rules on a candidate move (src_bin -> dest_bin).

    Rules enforced:
      1. Blocked aisle / blocked bin check (neither source nor destination may be blocked).
      2. Source occupancy check (source holds the specified SKU) and destination availability.
      3. Temperature zone match (sku.temp_zone == dest_bin.temp_zone).
      4. Weight limit (sku.weight_kg <= dest_bin.max_weight_kg).
      5. Location size class fit (sku.size_class <= dest_bin.size_class).
      6. Expiry order / FEFO protection:
         - Urgent perishables (expiry_days <= 14) cannot be demoted further from dispatch.
         - Short-life perishables (expiry_days <= 30) cannot be placed on level 4 high racks.
    """
    violations: list[str] = []
    warnings: list[str] = []
    blocked_aisles = blocked_aisles or set()
    cfg = rule_config or DEFAULT_RULE_CONFIG

    if src_bin["bin_id"] == dest_bin["bin_id"]:
        violations.append(f"SELF_MOVE: Source and destination are identical ({src_bin['bin_id']}).")

    # 1. Blocked aisle / bin
    if int(src_bin.get("is_blocked", 0)) == 1 or int(src_bin["aisle"]) in blocked_aisles:
        violations.append(
            f"BLOCKED_SOURCE: Source bin {src_bin['bin_id']} (aisle {src_bin['aisle']}) is blocked."
        )
    if int(dest_bin.get("is_blocked", 0)) == 1 or int(dest_bin["aisle"]) in blocked_aisles:
        violations.append(
            f"BLOCKED_AISLE: Destination bin {dest_bin['bin_id']} (aisle {dest_bin['aisle']}) is blocked."
        )

    # 2. Source / destination status
    if src_bin.get("status") != "occupied" or src_bin.get("sku_id") != sku["sku_id"]:
        violations.append(
            f"SOURCE_MISMATCH: Bin {src_bin['bin_id']} does not hold {sku['sku_id']} "
            f"(status={src_bin.get('status')}, sku={src_bin.get('sku_id')})."
        )
    if dest_bin.get("status") not in allow_dest_statuses:
        violations.append(
            f"DEST_NOT_VACANT: Destination bin {dest_bin['bin_id']} has status '{dest_bin.get('status')}'."
        )

    # 3. Temperature zone
    if sku["temp_zone"] != dest_bin["temp_zone"]:
        violations.append(
            f"TEMPERATURE_MISMATCH: {sku['sku_id']} requires '{sku['temp_zone']}' "
            f"but {dest_bin['bin_id']} is '{dest_bin['temp_zone']}'."
        )

    # 4. Weight limit
    sku_weight = float(sku["weight_kg"])
    max_weight = float(dest_bin["max_weight_kg"])
    if sku_weight > max_weight:
        violations.append(
            f"WEIGHT_EXCEEDED: {sku['sku_id']} ({sku_weight:.1f} kg) exceeds "
            f"{dest_bin['bin_id']} limit ({max_weight:.1f} kg)."
        )
    elif sku_weight > cfg.near_weight_limit_ratio * max_weight:
        warnings.append(
            f"NEAR_WEIGHT_LIMIT: {sku['sku_id']} ({sku_weight:.1f} kg) is >92% of "
            f"{dest_bin['bin_id']} capacity ({max_weight:.1f} kg)."
        )

    # 5. Location size class
    sku_size = str(sku["size_class"])
    bin_size = str(dest_bin["size_class"])
    if SIZE_RANK[sku_size] > SIZE_RANK[bin_size]:
        violations.append(
            f"SIZE_MISMATCH: {sku['sku_id']} (size {sku_size}) does not fit "
            f"into {dest_bin['bin_id']} (size {bin_size})."
        )

    # 6. Expiry order / FEFO rule
    is_perishable = int(sku.get("is_perishable", 0)) == 1
    expiry_days = sku.get("expiry_days")
    if is_perishable and expiry_days is not None and not _is_nan(expiry_days):
        exp_int = int(expiry_days)
        if exp_int <= cfg.urgent_expiry_days and float(dest_bin["distance_m"]) > float(src_bin["distance_m"]):
            violations.append(
                f"EXPIRY_ORDER_VIOLATION: Urgent perishable {sku['sku_id']} ({exp_int}d left) "
                f"cannot be demoted farther from dispatch ({src_bin['distance_m']}m -> {dest_bin['distance_m']}m)."
            )
        if exp_int <= cfg.perishable_high_rack_expiry_days and int(dest_bin["level"]) >= 4:
            violations.append(
                f"EXPIRY_HIGH_RACK: Short-expiry {sku['sku_id']} ({exp_int}d left) "
                f"cannot be placed on top rack level {dest_bin['level']} ({dest_bin['bin_id']})."
            )
        elif exp_int <= cfg.perishable_high_rack_expiry_days:
            warnings.append(
                f"PERISHABLE_PRIORITY: {sku['sku_id']} expires in {exp_int} days (FEFO tracked)."
            )

    return ValidationResult(
        is_valid=len(violations) == 0,
        violations=violations,
        warnings=warnings,
    )


def validate_chain(
    moves: Sequence[SwapMove],
    bins_by_id: Mapping[str, Mapping[str, Any]],
    skus_by_id: Mapping[str, Mapping[str, Any]],
    *,
    vacancy_bin_id: str | None = None,
    min_moves: int = 2,
    max_moves: int = MAX_CHAIN_DEPTH,
    blocked_aisles: set[int] | None = None,
    rule_config: RuleConfig | None = None,
) -> ValidationResult:
    """Validate an entire vacancy chain sequentially against simulated bin state transitions."""
    if not moves:
        return ValidationResult(is_valid=False, violations=["EMPTY_CHAIN: Chain has 0 moves."])

    if len(moves) < min_moves or len(moves) > max_moves:
        return ValidationResult(
            is_valid=False,
            violations=[
                f"CHAIN_LENGTH_OUT_OF_BOUNDS: Chain has {len(moves)} moves "
                f"(allowed {min_moves}..{max_moves})."
            ],
        )

    if vacancy_bin_id is not None and moves[0].to_bin != vacancy_bin_id:
        return ValidationResult(
            is_valid=False,
            violations=[
                f"VACANCY_MISMATCH: First move must target held vacancy {vacancy_bin_id}, "
                f"got {moves[0].to_bin}."
            ],
        )

    # Simulate mutable copy only for bins touched by the chain (O(k) instead of O(N))
    touched_ids = {m.from_bin for m in moves} | {m.to_bin for m in moves}
    sim_bins = {
        bid: dict(bins_by_id[bid])
        for bid in touched_ids
        if bid in bins_by_id
    }
    all_violations: list[str] = []
    all_warnings: list[str] = []

    for idx, move in enumerate(moves):
        if move.from_bin not in sim_bins or move.to_bin not in sim_bins:
            all_violations.append(
                f"UNKNOWN_BIN: Move {move.step} references unknown bin ({move.from_bin} -> {move.to_bin})."
            )
            continue
        if move.sku_id not in skus_by_id:
            all_violations.append(f"UNKNOWN_SKU: Move {move.step} references unknown SKU {move.sku_id}.")
            continue

        if idx > 0 and move.to_bin != moves[idx - 1].from_bin:
            all_violations.append(
                f"DISCONNECTED_CHAIN: Move {move.step} targets {move.to_bin}, "
                f"expected previous vacated bin {moves[idx - 1].from_bin}."
            )

        src = sim_bins[move.from_bin]
        dst = sim_bins[move.to_bin]
        sku = skus_by_id[move.sku_id]

        res = validate_single_move(
            sku=sku,
            src_bin=src,
            dest_bin=dst,
            blocked_aisles=blocked_aisles,
            rule_config=rule_config,
        )
        all_violations.extend(res.violations)
        all_warnings.extend(res.warnings)

        if res.is_valid:
            # Advance simulated state: dst becomes occupied by sku, src becomes empty
            dst["status"] = "occupied"
            dst["sku_id"] = move.sku_id
            src["status"] = "empty"
            src["sku_id"] = None

    return ValidationResult(
        is_valid=len(all_violations) == 0,
        violations=all_violations,
        warnings=list(dict.fromkeys(all_warnings)),
    )


def _is_nan(val: Any) -> bool:
    try:
        return val != val
    except Exception:
        return False
