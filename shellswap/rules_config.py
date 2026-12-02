"""Planner-tunable safety-rule thresholds, persisted in the sim_meta key/value table."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

_META_KEYS = {
    "urgent_expiry_days": "rule_urgent_expiry_days",
    "perishable_high_rack_expiry_days": "rule_perishable_high_rack_expiry_days",
    "max_chain_depth": "rule_max_chain_depth",
    "near_weight_limit_ratio": "rule_near_weight_limit_ratio",
}


@dataclass(frozen=True)
class RuleConfig:
    """Tunable thresholds for shellswap.validator's safety rules.

    Defaults match the values that were hardcoded module constants before this
    became configurable, so an untouched installation behaves identically to before.
    """

    urgent_expiry_days: int = 14
    perishable_high_rack_expiry_days: int = 30
    max_chain_depth: int = 5
    near_weight_limit_ratio: float = 0.92


DEFAULT_RULE_CONFIG = RuleConfig()


def load_rule_config(conn: sqlite3.Connection) -> RuleConfig:
    """Read any saved rule overrides from sim_meta; fall back to defaults per-field."""
    rows = conn.execute(
        "SELECT key, value FROM sim_meta WHERE key IN (?, ?, ?, ?)",
        tuple(_META_KEYS.values()),
    ).fetchall()
    saved = {row["key"]: row["value"] for row in rows}

    defaults = RuleConfig()
    kwargs = {}
    for field, meta_key in _META_KEYS.items():
        if meta_key not in saved:
            continue
        default_val = getattr(defaults, field)
        caster = type(default_val)
        kwargs[field] = caster(saved[meta_key])
    return RuleConfig(**{**defaults.__dict__, **kwargs})


def save_rule_config(conn: sqlite3.Connection, cfg: RuleConfig) -> None:
    """Persist cfg's fields into sim_meta so they survive future reruns/restarts."""
    rows = [(_META_KEYS[field], str(getattr(cfg, field))) for field in _META_KEYS]
    conn.executemany(
        "INSERT OR REPLACE INTO sim_meta (key, value) VALUES (?, ?)",
        rows,
    )
    conn.commit()
