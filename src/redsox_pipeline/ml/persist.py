"""Persist the model: ml.model_version (upsert on (model_name, version)),
ml.pitch_prediction (sync per model version), and a joblib bundle for the app."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from .. import load as L

PREDICTION_COLS = ["model_version_id", "game_pk", "at_bat_index", "pitch_number", "predicted_value"]


def _json(obj: Any) -> str:
    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (date, pd.Timestamp)):
            return o.isoformat()
        return str(o)
    return json.dumps(obj, default=default, sort_keys=True)


def upsert_model_version(engine: Engine, model_name: str, version: str, target: str,
                         window: tuple[date, date], hyperparams: dict, eval_metrics: dict) -> int:
    """Insert or update one model version; returns model_version_id (stable across reruns)."""
    with engine.begin() as conn:
        return int(conn.execute(text("""
            INSERT INTO ml.model_version (model_name, version, target, training_window, hyperparams, eval_metrics)
            VALUES (:n, :v, :t, daterange(:s, :e, '[]'), CAST(:h AS jsonb), CAST(:m AS jsonb))
            ON CONFLICT (model_name, version) DO UPDATE
               SET target = EXCLUDED.target, training_window = EXCLUDED.training_window,
                   hyperparams = EXCLUDED.hyperparams, eval_metrics = EXCLUDED.eval_metrics,
                   trained_at = now()
            RETURNING model_version_id"""),
            {"n": model_name, "v": version, "t": target, "s": window[0], "e": window[1],
             "h": _json(hyperparams), "m": _json(eval_metrics)}).scalar())


def sync_predictions(engine: Engine, model_version_id: int, preds: pd.DataFrame) -> dict[str, int]:
    """Make ml.pitch_prediction for this version equal to ``preds`` (one transaction).

    Unchanged rows are left alone (predicted_at keeps its original value), changed
    values are updated, missing rows inserted and stale rows deleted.
    """
    df = preds[["game_pk", "at_bat_index", "pitch_number", "predicted_value"]].copy()
    df.insert(0, "model_version_id", model_version_id)
    df["predicted_value"] = df["predicted_value"].astype(float).round(4)
    table = "ml.pitch_prediction"
    with engine.begin() as conn:
        stg = L._stage(conn, df, table, PREDICTION_COLS)
        key = ("t.model_version_id = s.model_version_id AND t.game_pk = s.game_pk "
               "AND t.at_bat_index = s.at_bat_index AND t.pitch_number = s.pitch_number")
        deleted = conn.execute(text(f"""
            DELETE FROM {table} t WHERE t.model_version_id = :id
               AND NOT EXISTS (SELECT 1 FROM {stg} s WHERE {key})"""), {"id": model_version_id}).rowcount
        flags = [r[0] for r in conn.exec_driver_sql(f"""
            INSERT INTO {table} AS t ({', '.join(PREDICTION_COLS)})
            SELECT {', '.join(PREDICTION_COLS)} FROM {stg}
            ON CONFLICT (model_version_id, game_pk, at_bat_index, pitch_number) DO UPDATE
               SET predicted_value = EXCLUDED.predicted_value, predicted_at = now()
             WHERE t.predicted_value IS DISTINCT FROM EXCLUDED.predicted_value
            RETURNING (xmax = 0)""").fetchall()]
    return {"inserted": sum(flags), "updated": len(flags) - sum(flags), "deleted": deleted}


def count_predictions(engine: Engine, model_version_id: int) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text("SELECT count(*) FROM ml.pitch_prediction WHERE model_version_id = :i"),
                                {"i": model_version_id}).scalar())


def save_bundle(path: Path, bundle: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_bundle(path: Path) -> dict:
    return joblib.load(path)
