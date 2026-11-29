"""Drift monitoring, subgroup evaluation, and challenger retraining for MP284."""

from __future__ import annotations

import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.mp284.clean import clean_dataframe
from src.mp284.logging_config import configure_logging
from src.mp284.train import compute_sha256, load_params

PARAMS_PATH = Path("params.yaml")
ROUTE_ZONES: tuple[str, ...] = ("Central", "Suburb", "Old City")

logger = configure_logging("mp284.monitor")


def compute_psi(
    expected: pd.Series,
    actual: pd.Series,
    bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index between baseline and current numeric series."""
    exp_arr = expected.dropna().to_numpy(dtype=float)
    act_arr = actual.dropna().to_numpy(dtype=float)

    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    exp_pct = np.clip(exp_counts / len(exp_arr), eps, None)
    act_pct = np.clip(act_counts / len(act_arr), eps, None)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 4)


def compute_all_psi(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_features: list[str],
    bins: int = 10,
) -> tuple[dict[str, float], str]:
    """Compute 10-bin PSI for each numeric feature and identify most drifted."""
    psi_scores = {
        col: compute_psi(train_df[col], later_df[col], bins=bins)
        for col in numeric_features
    }
    most_drifted = max(psi_scores, key=lambda col: psi_scores[col])
    return psi_scores, most_drifted


def compute_group_mae(
    model: Any,
    later_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    groups: tuple[str, ...] = ROUTE_ZONES,
) -> tuple[dict[str, float], str]:
    """Compute MAE per route_zone on later.csv and identify worst-served group."""
    mae_by_group: dict[str, float] = {}
    for zone in groups:
        subset = later_df[later_df["route_zone"] == zone]
        if subset.empty:
            raise ValueError(f"No rows found for route_zone={zone!r} in later dataset.")
        preds = model.predict(subset[feature_cols])
        mae_by_group[zone] = round(float(mean_absolute_error(subset[target_col], preds)), 4)

    worst_group = max(mae_by_group, key=lambda z: mae_by_group[z])
    return mae_by_group, worst_group


def _ensure_portable_artifact_root(tracking_uri: str, experiment_name: str) -> None:
    """Redirect unwritable or foreign-host file:// experiment artifact locations to ./mlruns."""
    if not tracking_uri.startswith("sqlite:///"):
        return
    db_path = Path(tracking_uri.removeprefix("sqlite:///"))
    if not db_path.exists():
        return

    cwd = Path.cwd().resolve()
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT experiment_id, artifact_location FROM experiments WHERE name = ?",
            (experiment_name,),
        ).fetchall()
        for exp_id, loc in rows:
            if not loc or not loc.startswith("file:"):
                continue
            parsed = urlparse(loc)
            raw_path = unquote(parsed.path)
            if os.name == "nt" and raw_path.startswith("/"):
                raw_path = raw_path.lstrip("/")
            local_path = Path(raw_path).resolve()
            if cwd in local_path.parents or local_path == cwd:
                continue
            target_dir = (cwd / "mlruns" / str(exp_id)).resolve()
            target_dir.mkdir(parents=True, exist_ok=True)
            conn.execute(
                "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
                (target_dir.as_uri(), exp_id),
            )
        conn.commit()
    finally:
        conn.close()


def _load_v1_model(
    client: MlflowClient,
    registered_model_name: str,
    model_path: Path,
) -> Any:
    """Load the v1 model from MLflow version 1 when available, else from model_path."""
    try:
        champion_mv = client.get_model_version_by_alias(registered_model_name, "champion")
        if int(champion_mv.version) != 1:
            return mlflow.sklearn.load_model(f"models:/{registered_model_name}/1")
    except Exception:
        pass
    return joblib.load(model_path)


def update_findings_monitoring(
    findings_path: Path,
    psi_scores: dict[str, float],
    most_drifted_feature: str,
    mae_by_group: dict[str, float],
    worst_served_group: str,
    mae_v1_on_check: float,
    mae_v2_on_check: float,
    decision: str,
    champion_version: int | None = None,
) -> None:
    """Update only monitoring (and tracking.champion_version if promoted) in findings.yaml."""
    content = findings_path.read_text(encoding="utf-8")
    newline = "\r\n" if "\r\n" in content else "\n"

    if champion_version is not None:
        tracking_pattern = re.compile(
            r"(^tracking:\r?\n.*?^[ \t]*champion_version:\s*)(\S+)",
            flags=re.MULTILINE | re.DOTALL,
        )
        if not tracking_pattern.search(content):
            raise ValueError(f"Could not find 'tracking.champion_version' in {findings_path}")
        content = tracking_pattern.sub(rf"\g<1>{champion_version}", content, count=1)

    monitoring_pattern = re.compile(
        r"(^monitoring:\r?\n)(.*?)(?=^\S|\Z)",
        flags=re.MULTILINE | re.DOTALL,
    )
    match = monitoring_pattern.search(content)
    if not match:
        raise ValueError(f"Could not find 'monitoring:' section in {findings_path}")

    new_monitoring_body = (
        f"  psi:                     # cleaned train.csv vs later.csv, 10 bins{newline}"
        f"    distance_km: {psi_scores['distance_km']}{newline}"
        f"    tiffins: {psi_scores['tiffins']}{newline}"
        f"    handovers: {psi_scores['handovers']}{newline}"
        f"    wait_at_station_min: {psi_scores['wait_at_station_min']}{newline}"
        f"    rider_age: {psi_scores['rider_age']}{newline}"
        f"    temp_c: {psi_scores['temp_c']}{newline}"
        f'  most_drifted_feature: "{most_drifted_feature}"{newline}'
        f"  mae_by_group:            # v1 on later.csv, per value of route_zone{newline}"
        f"    'Central': {mae_by_group['Central']}{newline}"
        f"    'Suburb': {mae_by_group['Suburb']}{newline}"
        f"    'Old City': {mae_by_group['Old City']}{newline}"
        f'  worst_served_group: "{worst_served_group}"{newline}'
        f"  mae_v1_on_check: {mae_v1_on_check}    # v1 on the last 30% of later.csv (by date){newline}"
        f"  mae_v2_on_check: {mae_v2_on_check}    # v2 on the same rows{newline}"
        f'  decision: "{decision}"           # promote or keep{newline}'
    )

    updated = content[: match.start(2)] + new_monitoring_body + content[match.end(2) :]
    findings_path.write_text(updated, encoding="utf-8")


def run_monitoring(params_path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Execute drift checks, subgroup evaluation, v2 retraining, and promotion decision."""
    params = load_params(params_path)
    paths = params["paths"]

    raw_train_path = Path(paths["raw_train"])
    raw_later_path = Path(paths["raw_later"])
    findings_path = Path(paths["findings"])
    model_path = Path(paths["model_path"])

    target_col: str = params["target"]
    numeric_features: list[str] = list(params["numeric_features"])
    categorical_features: list[str] = list(params["categorical_features"])
    feature_cols = numeric_features + categorical_features

    tracking_uri: str = params["tracking_uri"]
    experiment_name: str = params["experiment_name"]
    registered_model_name: str = params["registered_model_name"]
    promotion_threshold = float(params["promotion_threshold"])

    data_sha256 = compute_sha256(raw_train_path)
    train_df = clean_dataframe(pd.read_csv(raw_train_path), is_train=True)
    later_df = clean_dataframe(pd.read_csv(raw_later_path), is_train=False)

    psi_scores, most_drifted_feature = compute_all_psi(
        train_df, later_df, numeric_features=numeric_features, bins=10
    )
    logger.info(
        "drift_computed",
        extra={
            "event": "drift_computed",
            "most_drifted_feature": most_drifted_feature,
            "max_psi": psi_scores[most_drifted_feature],
        },
    )

    _ensure_portable_artifact_root(tracking_uri, experiment_name)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    v1_model = _load_v1_model(client, registered_model_name, model_path)
    mae_by_group, worst_served_group = compute_group_mae(
        v1_model, later_df, feature_cols=feature_cols, target_col=target_col
    )
    logger.info(
        "subgroup_mae_computed",
        extra={
            "event": "subgroup_mae_computed",
            "worst_served_group": worst_served_group,
            "mae_by_group": mae_by_group,
        },
    )

    later_sorted = later_df.sort_values("date", ascending=True, kind="mergesort").reset_index(
        drop=True
    )
    split_idx = int(0.7 * len(later_sorted))
    retrain_later = later_sorted.iloc[:split_idx]
    check_later = later_sorted.iloc[split_idx:]

    combined_train = pd.concat([train_df, retrain_later], ignore_index=True)
    v2_pipeline = clone(v1_model)
    v2_pipeline.fit(combined_train[feature_cols], combined_train[target_col])

    mae_v1_on_check = round(
        float(
            mean_absolute_error(
                check_later[target_col], v1_model.predict(check_later[feature_cols])
            )
        ),
        4,
    )
    mae_v2_on_check = round(
        float(
            mean_absolute_error(
                check_later[target_col], v2_pipeline.predict(check_later[feature_cols])
            )
        ),
        4,
    )

    with mlflow.start_run(run_name="v2-monitor-retrain") as run:
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("model_type", type(v2_pipeline.named_steps["regressor"]).__name__)
        mlflow.log_param("retrain_rows", len(combined_train))
        mlflow.log_param("check_rows", len(check_later))
        mlflow.log_metric("mae_v1_on_check", mae_v1_on_check)
        mlflow.log_metric("mae_check", mae_v2_on_check)
        model_info = mlflow.sklearn.log_model(
            sk_model=v2_pipeline,
            name="model",
            serialization_format="cloudpickle",
            input_example=combined_train[feature_cols].head(5),
        )
        v2_run_id = run.info.run_id

    mv = mlflow.register_model(model_info.model_uri, registered_model_name)
    v2_version = int(mv.version)

    promote = mae_v2_on_check <= (1.0 - promotion_threshold) * mae_v1_on_check
    if promote:
        client.set_registered_model_alias(
            registered_model_name, "champion", str(v2_version)
        )
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(v2_pipeline, model_path)
        decision = "promote"
        champion_version: int | None = v2_version
    else:
        client.set_registered_model_alias(registered_model_name, "champion", "1")
        decision = "keep"
        champion_version = None

    update_findings_monitoring(
        findings_path=findings_path,
        psi_scores=psi_scores,
        most_drifted_feature=most_drifted_feature,
        mae_by_group=mae_by_group,
        worst_served_group=worst_served_group,
        mae_v1_on_check=mae_v1_on_check,
        mae_v2_on_check=mae_v2_on_check,
        decision=decision,
        champion_version=champion_version,
    )

    result = {
        "psi": psi_scores,
        "most_drifted_feature": most_drifted_feature,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "mae_v1_on_check": mae_v1_on_check,
        "mae_v2_on_check": mae_v2_on_check,
        "decision": decision,
        "v2_run_id": v2_run_id,
        "v2_version": v2_version,
        "champion_version": champion_version if champion_version is not None else 1,
    }
    logger.info(
        "monitoring_completed",
        extra={"event": "monitoring_completed", **result},
    )
    return result


if __name__ == "__main__":
    run_monitoring()
