"""Program-level empirical-Bayes baseline for separate response domains.

This scalar baseline is distinct from the specialized bivariate P1 hierarchy.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from math import erf, log, sqrt
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .evaluation_contract import evaluation_time_day


Z90 = 1.6448536269514722
Z95 = 1.959963984540054


@dataclass(frozen=True)
class FitSummary:
    superdomain: str
    canonical_analyte: str
    n_records: int
    n_series: int
    n_clusters: int
    n_longitudinal_series: int
    method_families: tuple[str, ...]
    time_scales: tuple[str, ...]
    time_min: float
    time_max: float
    intercept: float
    slope: float
    intercept_scale: float
    slope_scale: float
    residual_scale: float
    risk_sign: int | None
    method_effects: dict[str, float]
    pooling_level: str = "analyte_specific"
    shrinkage_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelBundle:
    schema_version: str
    fits: dict[tuple[str, str], FitSummary]
    training_records: int
    training_clusters: int
    excluded_records: int
    exclusions: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "training_records": self.training_records,
            "training_clusters": self.training_clusters,
            "excluded_records": self.excluded_records,
            "exclusions": self.exclusions,
            "fits": [self.fits[key].to_dict() for key in sorted(self.fits)],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ModelBundle":
        fits: dict[tuple[str, str], FitSummary] = {}
        for raw in payload.get("fits", []):
            item = dict(raw)
            item["method_families"] = tuple(item.get("method_families", ()))
            item["time_scales"] = tuple(item.get("time_scales", ()))
            item["method_effects"] = {
                str(key): float(value)
                for key, value in dict(item.get("method_effects", {})).items()
            }
            fit = FitSummary(**item)
            fits[(fit.superdomain, fit.canonical_analyte)] = fit
        return cls(
            schema_version=str(payload["schema_version"]),
            fits=fits,
            training_records=int(payload["training_records"]),
            training_clusters=int(payload["training_clusters"]),
            excluded_records=int(payload["excluded_records"]),
            exclusions={
                str(key): int(value)
                for key, value in dict(payload.get("exclusions", {})).items()
            },
        )


def fit_hierarchical_baseline(
    formal: pd.DataFrame,
    *,
    min_clusters: int = 3,
    analyte_prior_clusters: float = 3.0,
) -> ModelBundle:
    """Fit robust series trajectories using formal records only.

    Every series is reduced to one value per time coordinate before fitting.  The
    slope is then shrunk according to its number of time points toward the
    domain/analyte median, while the final fit is summarized at equal cluster
    level.  Holdout rows are rejected at the input boundary.
    """

    if formal.empty:
        return ModelBundle("mosaic-eb-0.1", {}, 0, 0, 0, {"empty_input": 0})
    if "library_role" in formal and formal["library_role"].eq("independent_holdout").any():
        raise ValueError("Independent holdout records cannot be used for fitting")
    excluded: dict[str, int] = {}
    eligible = formal.copy()
    if "training_excluded" in eligible:
        excluded["training_excluded"] = int(eligible["training_excluded"].astype(bool).sum())
        eligible = eligible.loc[~eligible["training_excluded"].astype(bool)]
    required_mask = (
        eligible.get("effect_model_eligible", pd.Series(False, index=eligible.index)).astype(bool)
        & pd.to_numeric(eligible.get("normalized_value"), errors="coerce").notna()
        & eligible.get("experiment_cluster_id", pd.Series(index=eligible.index, dtype="object")).notna()
    )
    excluded["missing_or_rejected_normalization"] = int((~required_mask).sum())
    eligible = eligible.loc[required_mask].copy()
    if eligible.empty:
        return ModelBundle("mosaic-eb-0.1", {}, 0, 0, int(len(formal)), excluded)
    eligible["_t"] = eligible.apply(lambda row: evaluation_time_day(row)[0], axis=1)
    excluded["non_comparable_time_scale"] = int(eligible["_t"].isna().sum())
    eligible = eligible.loc[eligible["_t"].notna()].copy()
    eligible["time_scale"] = "calendar_day"
    eligible["_y"] = pd.to_numeric(eligible["normalized_value"], errors="coerce")
    eligible["_x"] = np.log1p(np.maximum(eligible["_t"].astype(float), 0.0))
    series = _aggregate_series(eligible)
    fits: dict[tuple[str, str], FitSummary] = {}
    fitted_domains: set[str] = set()
    for domain, domain_group in series.groupby("superdomain", dropna=False):
        if pd.isna(domain):
            continue
        domain_id = str(domain)
        pooled = _fit_domain_analyte(
            domain_group, domain_id, "__POOLED__", min_clusters=min_clusters
        )
        if pooled is None:
            continue
        pooled = replace(
            pooled, pooling_level="superdomain_pooled", shrinkage_weight=0.0
        )
        fits[(domain_id, "__POOLED__")] = pooled
        fitted_domains.add(domain_id)
        for analyte, group in domain_group.groupby("canonical_analyte", dropna=False):
            if pd.isna(analyte):
                continue
            exact = _fit_domain_analyte(
                group, domain_id, str(analyte), min_clusters=1
            )
            if exact is not None:
                fits[(domain_id, str(analyte))] = _shrink_fit(
                    exact, pooled, prior_clusters=analyte_prior_clusters
                )
    used_mask = eligible["superdomain"].astype(str).isin(fitted_domains)
    excluded["below_minimum_cluster_fit"] = int((~used_mask).sum())
    used = eligible.loc[used_mask]
    return ModelBundle(
        schema_version="mosaic-eb-0.1",
        fits=fits,
        training_records=int(len(used)),
        training_clusters=int(used["experiment_cluster_id"].nunique()),
        excluded_records=int(len(formal) - len(used)),
        exclusions=excluded,
    )


def predict_one(
    bundle: ModelBundle,
    record: Mapping[str, Any],
    *,
    allow_out_of_domain: bool = False,
) -> dict[str, Any]:
    domain = str(record.get("superdomain") or record.get("compatible_superdomain") or "")
    analyte = str(record.get("canonical_analyte") or record.get("analyte") or record.get("metal") or "")
    fit = bundle.fits.get((domain, analyte)) or bundle.fits.get((domain, "__POOLED__"))
    if fit is None:
        return _rejected_prediction(
            domain, analyte, "INSUFFICIENT_EVIDENCE", "no_formal_fit_for_superdomain"
        )
    time_value, _ = evaluation_time_day(record)
    time_scale = "calendar_day" if time_value is not None else None
    if time_value is None or time_value < 0:
        return _rejected_prediction(domain, analyte, "INSUFFICIENT_EVIDENCE", "missing_or_invalid_time_coordinate")
    if time_scale not in fit.time_scales:
        return _rejected_prediction(domain, analyte, "OUT_OF_DOMAIN", "time_scale_not_seen_in_formal_library")
    method = str(record.get("method_family") or "")
    method_distance = 0.0 if method in fit.method_families else 0.25
    time_distance = 0.0 if fit.time_min <= time_value <= fit.time_max else min(1.0, abs(time_value - np.clip(time_value, fit.time_min, fit.time_max)) / max(fit.time_max - fit.time_min, 1.0))
    distance = min(1.0, method_distance + 0.5 * time_distance)
    if distance > 0.75 and not allow_out_of_domain:
        return _rejected_prediction(domain, analyte, "OUT_OF_DOMAIN", "method_or_time_distance_exceeds_gate", distance)
    x = log1p(time_value)
    method_shift = fit.method_effects.get(method, 0.0)
    mean = fit.intercept + method_shift + fit.slope * x
    sd = max(1e-8, sqrt(fit.residual_scale**2 + fit.intercept_scale**2 + (fit.slope_scale * x) ** 2))
    adverse_probability = None
    if fit.risk_sign is not None:
        adverse_probability = _normal_cdf(fit.risk_sign * fit.slope / max(fit.slope_scale, 1e-8))
    status = "PREDICTED" if distance <= 0.5 else "NEAR_OOD"
    return {
        "superdomain": domain,
        "canonical_analyte": analyte,
        "prediction_status": status,
        "mean": mean,
        "sd": sd,
        "lower_90": mean - Z90 * sd,
        "upper_90": mean + Z90 * sd,
        "lower_95": mean - Z95 * sd,
        "upper_95": mean + Z95 * sd,
        "probability_adverse_trend": adverse_probability,
        "ood_distance": distance,
        "method_seen": method in fit.method_families,
        "time_range_seen": fit.time_min <= time_value <= fit.time_max,
        "training_clusters": fit.n_clusters,
        "pooling_level": fit.pooling_level,
        "analyte_shrinkage_weight": fit.shrinkage_weight,
    }


def validate_external_holdout(
    bundle: ModelBundle,
    holdout: pd.DataFrame,
    *,
    allow_out_of_domain: bool = True,
) -> dict[str, Any]:
    """Evaluate fixed formal fits on holdout clusters without recalibration."""

    if holdout.empty:
        return {"records": 0, "clusters": 0, "domains": {}}
    rows: list[dict[str, Any]] = []
    for _, row in holdout.iterrows():
        observed = _finite(row.get("normalized_value"))
        if observed is None:
            continue
        prediction = predict_one(bundle, row, allow_out_of_domain=allow_out_of_domain)
        if "mean" not in prediction:
            continue
        rows.append({
            "experiment_cluster_id": row.get("experiment_cluster_id"),
            "superdomain": row.get("superdomain"),
            "canonical_analyte": row.get("canonical_analyte"),
            "observed": observed,
            "predicted": prediction["mean"],
            "lower_90": prediction["lower_90"],
            "upper_90": prediction["upper_90"],
            "ood_distance": prediction["ood_distance"],
            "prediction_status": prediction["prediction_status"],
        })
    scored = pd.DataFrame(rows)
    if scored.empty:
        return {"records": 0, "clusters": 0, "domains": {}, "rejection": "no_holdout_record_has_a_formal_fit"}
    domain_reports: dict[str, Any] = {}
    for domain, group in scored.groupby("superdomain", dropna=False):
        cluster = group.groupby("experiment_cluster_id", dropna=False).agg(
            observed=("observed", "median"), predicted=("predicted", "median"), lower_90=("lower_90", "median"), upper_90=("upper_90", "median")
        )
        error = cluster["predicted"] - cluster["observed"]
        domain_reports[str(domain)] = {
            "records": int(len(group)),
            "clusters": int(len(cluster)),
            "mae_cluster_equal": float(np.mean(np.abs(error))),
            "rmse_cluster_equal": float(np.sqrt(np.mean(error**2))),
            "coverage_90_cluster_equal": float(np.mean((cluster["observed"] >= cluster["lower_90"]) & (cluster["observed"] <= cluster["upper_90"]))),
            "near_or_out_of_domain_records": int((group["ood_distance"] > 0.5).sum()),
        }
    return {"records": int(len(scored)), "clusters": int(scored["experiment_cluster_id"].nunique()), "domains": domain_reports}


def cross_validate_formal_clusters(
    formal: pd.DataFrame,
    *,
    min_training_clusters: int = 2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Leave out one whole formal experiment cluster at a time.

    This diagnostic never reads or scores the independent holdout library. It is
    intended for model development before the final configuration is frozen.
    """

    if formal.empty:
        return pd.DataFrame(), {"records": 0, "clusters": 0, "domains": {}}
    if "library_role" in formal and formal["library_role"].eq("independent_holdout").any():
        raise ValueError("Independent holdout records cannot enter formal cross-validation")
    cluster_ids = sorted(formal["experiment_cluster_id"].dropna().astype(str).unique())
    rows: list[dict[str, Any]] = []
    for cluster_id in cluster_ids:
        is_test = formal["experiment_cluster_id"].astype(str).eq(cluster_id)
        bundle = fit_hierarchical_baseline(
            formal.loc[~is_test], min_clusters=min_training_clusters
        )
        test = formal.loc[is_test]
        if "effect_model_eligible" in test:
            test = test.loc[test["effect_model_eligible"].astype(bool)]
        for _, row in test.iterrows():
            observed = _finite(row.get("normalized_value"))
            if observed is None:
                continue
            prediction = predict_one(bundle, row, allow_out_of_domain=True)
            if "mean" not in prediction:
                continue
            rows.append(
                {
                    "experiment_cluster_id": cluster_id,
                    "derived_record_id": row.get("derived_record_id"),
                    "superdomain": row.get("superdomain"),
                    "canonical_analyte": row.get("canonical_analyte"),
                    "observed": observed,
                    "predicted": prediction["mean"],
                    "sd": prediction["sd"],
                    "lower_90": prediction["lower_90"],
                    "upper_90": prediction["upper_90"],
                    "lower_95": prediction["lower_95"],
                    "upper_95": prediction["upper_95"],
                    "ood_distance": prediction["ood_distance"],
                    "prediction_status": prediction["prediction_status"],
                }
            )
    scored = pd.DataFrame(rows)
    return scored, _cluster_equal_validation_report(scored)


def _aggregate_series(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["superdomain", "canonical_analyte", "series_id", "experiment_cluster_id", "method_family", "time_scale", "time_order_value", "_x"]
    return frame.groupby(keys, dropna=False, sort=False).agg(_y=("_y", "median"), n_rows=("_y", "size")).reset_index()


def _fit_domain_analyte(group: pd.DataFrame, domain: str, analyte: str, *, min_clusters: int) -> FitSummary | None:
    if int(group["experiment_cluster_id"].nunique()) < min_clusters:
        return None
    series_rows: list[dict[str, Any]] = []
    for (source_analyte, series_id, cluster, method), item in group.groupby(
        ["canonical_analyte", "series_id", "experiment_cluster_id", "method_family"],
        dropna=False,
    ):
        item = item.sort_values("time_order_value")
        x = item["_x"].to_numpy(float)
        y = item["_y"].to_numpy(float)
        if len(item) >= 2 and np.ptp(x) > 1e-12:
            slope, intercept = np.polyfit(x, y, 1)
            residual = y - (intercept + slope * x)
        else:
            slope = np.nan
            intercept = float(np.median(y))
            residual = y - intercept
        series_rows.append({"source_analyte": source_analyte, "series_id": series_id, "cluster": cluster, "method": str(method), "slope": slope, "intercept": intercept, "n": len(item), "residual_scale": _mad(residual)})
    series_frame = pd.DataFrame(series_rows)
    # Collapse series within each experimental plan before estimating population
    # centres so the number of reported arms cannot increase a study's weight.
    cluster_frame = series_frame.groupby("cluster", dropna=False).agg(
        slope=("slope", "median"),
        intercept=("intercept", "median"),
        residual_scale=("residual_scale", "median"),
    ).reset_index()
    finite_slopes = cluster_frame.loc[cluster_frame["slope"].notna(), "slope"]
    slope_center = float(np.median(finite_slopes)) if not finite_slopes.empty else 0.0
    slope_scale = max(_mad(finite_slopes.to_numpy()) if len(finite_slopes) else 0.0, 1e-6)
    intercept_center = float(np.median(cluster_frame["intercept"]))
    intercept_scale = max(_mad(cluster_frame["intercept"].to_numpy()), 1e-6)
    residual_scale = max(float(np.median(cluster_frame["residual_scale"])), 1e-6)
    # Cluster-balanced method effects are intercept shifts around the global centre.
    cluster_method = series_frame.groupby(["cluster", "method"], dropna=False).agg(
        intercept=("intercept", "median")
    ).reset_index()
    method_effects = {
        str(method): float(np.median(item["intercept"]) - intercept_center)
        for method, item in cluster_method.groupby("method", dropna=False)
    }
    risk_sign = -1 if domain == "B1_TOTAL_INVENTORY" else (None if domain == "E1_BIOTIC_RESPONSE" else 1)
    n_series = len(group[["canonical_analyte", "series_id"]].drop_duplicates())
    return FitSummary(domain, analyte, int(group["n_rows"].sum()), n_series, int(group["experiment_cluster_id"].nunique()), int((series_frame["n"] >= 2).sum()), tuple(sorted(group["method_family"].astype(str).unique())), tuple(sorted(group["time_scale"].astype(str).unique())), float(group["time_order_value"].min()), float(group["time_order_value"].max()), intercept_center, slope_center, intercept_scale, slope_scale, residual_scale, risk_sign, method_effects)


def _shrink_fit(exact: FitSummary, pooled: FitSummary, *, prior_clusters: float) -> FitSummary:
    weight = exact.n_clusters / max(exact.n_clusters + prior_clusters, 1.0)
    method_effects = {}
    for method in set(exact.method_effects) | set(pooled.method_effects):
        method_effects[method] = (
            weight * exact.method_effects.get(method, 0.0)
            + (1.0 - weight) * pooled.method_effects.get(method, 0.0)
        )
    return replace(
        exact,
        intercept=weight * exact.intercept + (1.0 - weight) * pooled.intercept,
        slope=weight * exact.slope + (1.0 - weight) * pooled.slope,
        intercept_scale=max(exact.intercept_scale, pooled.intercept_scale),
        slope_scale=max(exact.slope_scale, pooled.slope_scale),
        residual_scale=max(exact.residual_scale, pooled.residual_scale),
        method_effects=method_effects,
        pooling_level="analyte_partial_pool",
        shrinkage_weight=float(weight),
    )


def _rejected_prediction(domain: str, analyte: str, status: str, reason: str, distance: float | None = None) -> dict[str, Any]:
    return {"superdomain": domain, "canonical_analyte": analyte, "prediction_status": status, "rejection_reason": reason, "ood_distance": distance}


def _canonical_calendar_time_scale(scale: Any, original_unit: Any = None) -> str | None:
    scale_text = str(scale or "").strip().lower()
    unit_text = str(original_unit or "").strip().lower()
    if scale_text == "calendar_day":
        return "calendar_day"
    if scale_text == "ordered:day" and unit_text in {"day", "days", "d"}:
        return "calendar_day"
    if not scale_text and unit_text in {"day", "days", "d", "calendar_day"}:
        return "calendar_day"
    return None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _mad(values: Iterable[float]) -> float:
    values = np.asarray(list(values), dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(float(value) / sqrt(2.0)))


def log1p(value: float) -> float:
    return log(1.0 + max(float(value), 0.0))


def _cluster_equal_validation_report(scored: pd.DataFrame) -> dict[str, Any]:
    if scored.empty:
        return {"records": 0, "clusters": 0, "domains": {}}

    def summarize(group: pd.DataFrame) -> dict[str, Any]:
        cluster = group.groupby("experiment_cluster_id", dropna=False).agg(
            observed=("observed", "median"),
            predicted=("predicted", "median"),
            lower_90=("lower_90", "median"),
            upper_90=("upper_90", "median"),
            lower_95=("lower_95", "median"),
            upper_95=("upper_95", "median"),
        )
        error = cluster["predicted"] - cluster["observed"]
        nonzero = cluster["observed"].abs() > 1e-12
        direction = np.sign(cluster.loc[nonzero, "predicted"]) == np.sign(
            cluster.loc[nonzero, "observed"]
        )
        return {
            "records": int(len(group)),
            "clusters": int(len(cluster)),
            "mae_cluster_equal": float(np.mean(np.abs(error))),
            "rmse_cluster_equal": float(np.sqrt(np.mean(error**2))),
            "coverage_90_cluster_equal": float(
                np.mean(
                    (cluster["observed"] >= cluster["lower_90"])
                    & (cluster["observed"] <= cluster["upper_90"])
                )
            ),
            "coverage_95_cluster_equal": float(
                np.mean(
                    (cluster["observed"] >= cluster["lower_95"])
                    & (cluster["observed"] <= cluster["upper_95"])
                )
            ),
            "direction_agreement_cluster_equal": (
                float(np.mean(direction)) if len(direction) else None
            ),
        }

    domains = {
        str(domain): summarize(group)
        for domain, group in scored.groupby("superdomain", dropna=False)
    }
    overall = summarize(scored)
    return {
        "records": int(len(scored)),
        "clusters": int(scored["experiment_cluster_id"].nunique()),
        "overall": overall,
        "domains": domains,
    }
