"""Fast-mover demand forecaster (GradientBoostingRegressor vs. moving-average baseline)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

FEATURE_COLUMNS = [
    "mean_7d",
    "mean_14d",
    "mean_30d",
    "mean_60d",
    "std_14d",
    "max_7d",
    "nonzero_14d",
    "trend_7_30",
    "ratio_7_30",
    "trend_14_60",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "days_to_xmas",
]


@dataclass
class ModelComparison:
    """Honest evaluation metrics comparing GradientBoostingRegressor vs. baseline."""

    val_day_idx: int
    horizon_days: int
    gbr_mae: float
    gbr_rmse: float
    ma_mae: float
    ma_rmse: float
    gbr_top800_recall: float
    ma_top800_recall: float
    gbr_beats_ma_mae: bool
    feature_importances: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "val_day_idx": self.val_day_idx,
            "horizon_days": self.horizon_days,
            "gbr_mae": round(self.gbr_mae, 4),
            "gbr_rmse": round(self.gbr_rmse, 4),
            "ma_mae": round(self.ma_mae, 4),
            "ma_rmse": round(self.ma_rmse, 4),
            "gbr_top800_recall": round(self.gbr_top800_recall, 4),
            "ma_top800_recall": round(self.ma_top800_recall, 4),
            "gbr_beats_ma_mae": self.gbr_beats_ma_mae,
            "feature_importances": {
                k: round(v, 4) for k, v in self.feature_importances.items()
            },
        }


def _build_picks_matrix(picks_df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[pd.Timestamp]]:
    """Pivot pick_history into a dense (n_skus, n_days) matrix sorted by day_idx."""
    day_dates = (
        picks_df[["day_idx", "date"]]
        .drop_duplicates()
        .sort_values("day_idx")
    )
    sku_ids = sorted(picks_df["sku_id"].unique().tolist())
    piv = (
        picks_df.pivot(index="sku_id", columns="day_idx", values="picks")
        .reindex(index=sku_ids, columns=day_dates["day_idx"].tolist(), fill_value=0)
        .fillna(0.0)
    )
    dates = [pd.Timestamp(d) for d in day_dates["date"].tolist()]
    return piv.to_numpy(dtype=np.float64), sku_ids, dates


def extract_features_at_cutoff(
    matrix: np.ndarray,
    dates: list[pd.Timestamp],
    cutoff_day: int,
) -> pd.DataFrame:
    """Compute leak-free features for every SKU using only days <= cutoff_day."""
    if cutoff_day < 6:
        raise ValueError(f"cutoff_day must be >= 6, got {cutoff_day}")

    end = cutoff_day + 1
    w7 = matrix[:, max(0, end - 7) : end]
    w14 = matrix[:, max(0, end - 14) : end]
    w30 = matrix[:, max(0, end - 30) : end]
    w60 = matrix[:, max(0, end - 60) : end]

    mean_7d = w7.mean(axis=1)
    mean_14d = w14.mean(axis=1)
    mean_30d = w30.mean(axis=1)
    mean_60d = w60.mean(axis=1)
    std_14d = w14.std(axis=1)
    max_7d = w7.max(axis=1)
    nonzero_14d = (w14 > 0).mean(axis=1)

    trend_7_30 = mean_7d - mean_30d
    ratio_7_30 = (mean_7d + 0.05) / (mean_30d + 0.05)
    trend_14_60 = mean_14d - mean_60d

    ref_date = dates[cutoff_day]
    dow = ref_date.day_of_week
    doy = ref_date.timetuple().tm_yday
    xmas = pd.Timestamp(year=ref_date.year, month=12, day=25)
    days_to_xmas = float((xmas - ref_date).days)

    n = matrix.shape[0]
    return pd.DataFrame(
        {
            "mean_7d": mean_7d,
            "mean_14d": mean_14d,
            "mean_30d": mean_30d,
            "mean_60d": mean_60d,
            "std_14d": std_14d,
            "max_7d": max_7d,
            "nonzero_14d": nonzero_14d,
            "trend_7_30": trend_7_30,
            "ratio_7_30": ratio_7_30,
            "trend_14_60": trend_14_60,
            "dow_sin": np.full(n, math.sin(2.0 * math.pi * dow / 7.0)),
            "dow_cos": np.full(n, math.cos(2.0 * math.pi * dow / 7.0)),
            "doy_sin": np.full(n, math.sin(2.0 * math.pi * doy / 365.25)),
            "doy_cos": np.full(n, math.cos(2.0 * math.pi * doy / 365.25)),
            "days_to_xmas": np.full(n, days_to_xmas),
        }
    )


class FastMoverForecaster:
    """Gradient Boosted Regressor for near-term SKU daily pick rate forecasting."""

    def __init__(self, seed: int = 42, horizon_days: int = 7) -> None:
        self.seed = seed
        self.horizon_days = horizon_days
        self.model = GradientBoostingRegressor(
            n_estimators=120,
            max_depth=3,
            learning_rate=0.06,
            subsample=0.85,
            random_state=seed,
        )
        self.is_fitted = False
        self.comparison: Optional[ModelComparison] = None
        self._cached_matrix_key: Optional[tuple[int, int]] = None
        self._cached_matrix: Optional[tuple[np.ndarray, list[str], list[pd.Timestamp]]] = None

    def _get_matrix(self, picks_df: pd.DataFrame) -> tuple[np.ndarray, list[str], list[pd.Timestamp]]:
        key = (len(picks_df), int(picks_df["picks"].sum()))
        if self._cached_matrix_key != key or self._cached_matrix is None:
            self._cached_matrix = _build_picks_matrix(picks_df)
            self._cached_matrix_key = key
        return self._cached_matrix

    def fit_and_validate(
        self,
        picks_df: pd.DataFrame,
        history_days: int = 90,
        save_comparison_path: Optional[Path] = None,
    ) -> ModelComparison:
        """Train on rolling cutoffs in [30..history_days - 2*horizon] and validate on the final history window."""
        matrix, _, dates = self._get_matrix(picks_df)
        horizon = self.horizon_days

        # Validation cutoff sits strictly inside history_days so zero replay data leaks
        val_cutoff = history_days - horizon - 1
        train_cutoffs = list(range(30, val_cutoff - horizon + 1, 7))
        if not train_cutoffs:
            train_cutoffs = [max(14, val_cutoff - horizon)]

        x_parts = []
        y_parts = []
        for c in train_cutoffs:
            feats = extract_features_at_cutoff(matrix, dates, c)
            target = matrix[:, c + 1 : c + 1 + horizon].mean(axis=1)
            x_parts.append(feats)
            y_parts.append(target)

        x_train = pd.concat(x_parts, ignore_index=True)
        y_train = np.concatenate(y_parts)
        self.model.fit(x_train[FEATURE_COLUMNS], y_train)

        # Evaluate on held-out validation window [val_cutoff+1 .. val_cutoff+horizon]
        x_val = extract_features_at_cutoff(matrix, dates, val_cutoff)
        y_val = matrix[:, val_cutoff + 1 : val_cutoff + 1 + horizon].mean(axis=1)

        gbr_pred = np.clip(self.model.predict(x_val[FEATURE_COLUMNS]), 0.0, None)
        ma_pred = x_val["mean_14d"].to_numpy()

        top_actual = set(np.argsort(y_val)[-800:].tolist())
        top_gbr = set(np.argsort(gbr_pred)[-800:].tolist())
        top_ma = set(np.argsort(ma_pred)[-800:].tolist())

        gbr_mae = float(mean_absolute_error(y_val, gbr_pred))
        ma_mae = float(mean_absolute_error(y_val, ma_pred))
        importances = dict(zip(FEATURE_COLUMNS, self.model.feature_importances_.tolist()))

        self.comparison = ModelComparison(
            val_day_idx=val_cutoff,
            horizon_days=horizon,
            gbr_mae=gbr_mae,
            gbr_rmse=float(root_mean_squared_error(y_val, gbr_pred)),
            ma_mae=ma_mae,
            ma_rmse=float(root_mean_squared_error(y_val, ma_pred)),
            gbr_top800_recall=len(top_actual & top_gbr) / 800.0,
            ma_top800_recall=len(top_actual & top_ma) / 800.0,
            gbr_beats_ma_mae=gbr_mae <= ma_mae,
            feature_importances=importances,
        )

        # Refit on all cutoffs up to history_days - horizon - 1 (already includes up to val_cutoff - horizon,
        # now also include val_cutoff itself before day 90 replay begins).
        x_full = pd.concat([x_train, x_val], ignore_index=True)
        y_full = np.concatenate([y_train, y_val])
        self.model.fit(x_full[FEATURE_COLUMNS], y_full)
        self.is_fitted = True

        if save_comparison_path is not None:
            save_comparison_path = Path(save_comparison_path)
            save_comparison_path.parent.mkdir(parents=True, exist_ok=True)
            save_comparison_path.write_text(
                json.dumps(self.comparison.to_dict(), indent=2),
                encoding="utf-8",
            )

        return self.comparison

    def predict_sku_velocities(
        self,
        picks_df: pd.DataFrame,
        cutoff_day: int,
    ) -> dict[str, float]:
        """Return predicted near-term daily picks for each SKU at cutoff_day."""
        if not self.is_fitted:
            raise RuntimeError("FastMoverForecaster must be fitted before prediction.")
        matrix, sku_ids, dates = self._get_matrix(picks_df)
        feats = extract_features_at_cutoff(matrix, dates, cutoff_day)
        preds = np.clip(self.model.predict(feats[FEATURE_COLUMNS]), 0.0, None)
        return {sid: float(p) for sid, p in zip(sku_ids, preds)}


def build_standing_candidate_queue(
    bins_df: pd.DataFrame,
    predicted_picks: dict[str, float],
    top_n: int = 300,
) -> pd.DataFrame:
    """Rank occupied bins outside Zone A by expected travel saving if moved to front zone.

    Matches Stage 3 of Figure 1: standing queue of misplaced fast-moving SKUs.
    """
    occupied = bins_df[
        (bins_df["status"] == "occupied")
        & (bins_df["is_blocked"] == 0)
        & (bins_df["sku_id"].notna())
    ].copy()

    if occupied.empty:
        return pd.DataFrame(
            columns=["bin_id", "sku_id", "zone", "distance_m", "pred_picks", "potential_saving"]
        )

    zone_a_median_dist = float(
        bins_df.loc[bins_df["zone"] == "A", "distance_m"].median()
    )
    occupied["pred_picks"] = occupied["sku_id"].map(predicted_picks).fillna(0.0)
    occupied["potential_saving"] = occupied["pred_picks"] * np.maximum(
        0.0, occupied["distance_m"] - zone_a_median_dist
    )
    misplaced = occupied[occupied["zone"] != "A"].sort_values(
        ["potential_saving", "pred_picks"], ascending=[False, False]
    )
    return misplaced.head(top_n)[
        ["bin_id", "sku_id", "zone", "distance_m", "pred_picks", "potential_saving"]
    ].reset_index(drop=True)
