"""Load layer: database bootstrap, idempotent upserts, run bookkeeping, CSV export.

Idempotency strategy
--------------------
* Natural-key tables: COPY into a session temp table, then
  ``INSERT ... ON CONFLICT (pk) DO UPDATE ... WHERE row IS DISTINCT FROM EXCLUDED``.
  Re-running a window inserts nothing and updates nothing (rows_loaded = 0).
* ``core.player_team_history`` (BIGSERIAL key): synced on the logical key
  (player_id, team_id, valid_from) with UPDATE / INSERT ... WHERE NOT EXISTS /
  DELETE of stale versions for that team-season.
* ``raw.api_response`` (no unique key): a cached payload is only inserted if no
  row with the same (source, endpoint, request_params) exists.
* ``raw.statcast_file``: ``ON CONFLICT (date_from, date_to, checksum) DO NOTHING``.
"""
from __future__ import annotations

import json
import logging
import re
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine, make_url

from .clean import PRIMARY_KEYS, TABLE_COLUMNS
from .collect import RawRecord
from .config import PROJECT_ROOT, PipelineConfig
from .quality import CheckResult

log = logging.getLogger(__name__)

# Dimension tables first, facts last (FK dependency order).
LOAD_ORDER = [
    "core.dim_team", "core.dim_venue", "core.dim_pitch_type", "core.dim_player",
    "core.dim_game", "core.player_team_history", "core.fact_plate_appearance", "core.fact_pitch",
]

# Columns written on update but ignored when deciding whether a row changed.
AUDIT_COLUMNS = {"core.dim_player": {"updated_at"}, "core.fact_pitch": {"loaded_run_id"}}


# ---------------------------------------------------------------------------
# Database / schema bootstrap
# ---------------------------------------------------------------------------
def ensure_database(database_url: str) -> bool:
    """Create the target database if it does not exist. Returns True if created."""
    url = make_url(database_url)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :d"),
                                  {"d": url.database}).scalar()
            if exists:
                return False
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", url.database or ""):
                raise ValueError(f"refusing to create database with unusual name {url.database!r}")
            conn.execute(text(f'CREATE DATABASE "{url.database}"'))
            log.info("created database %s", url.database)
            return True
    finally:
        admin.dispose()


def get_engine(database_url: str) -> Engine:
    return create_engine(database_url, pool_pre_ping=True)


def schema_objects(schema_sql: str) -> list[str]:
    """Qualified names of every table / materialized view declared in schema.sql."""
    return re.findall(r"CREATE\s+(?:TABLE|MATERIALIZED\s+VIEW)\s+([a-z_]+\.[a-z_]+)", schema_sql, re.I)


def ensure_schema(engine: Engine, schema_sql_path: Path) -> str:
    """Run schema.sql once.

    schema.sql itself is not re-runnable (plain CREATE TABLE, unnamed CREATE
    INDEX), so we inspect the catalog first: all objects missing -> execute the
    whole file in one transaction; all present -> skip; partially present ->
    raise rather than guess.
    """
    sql = schema_sql_path.read_text(encoding="utf-8")
    objects = schema_objects(sql)
    with engine.connect() as conn:
        present = [o for o in objects
                   if conn.execute(text("SELECT to_regclass(:o)"), {"o": o}).scalar() is not None]
    if len(present) == len(objects):
        return "schema already present - skipped"
    if present:
        missing = sorted(set(objects) - set(present))
        raise RuntimeError(f"schema partially present; missing objects: {missing}")
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)
    return f"schema created ({len(objects)} tables / views)"


# ---------------------------------------------------------------------------
# Pipeline run bookkeeping (each statement auto-commits so a failure is persisted)
# ---------------------------------------------------------------------------
def start_run(engine: Engine, cfg: PipelineConfig, window_start: date, window_end: date) -> int:
    with engine.begin() as conn:
        return int(conn.execute(text("""
            INSERT INTO etl.pipeline_run (pipeline_name, run_type, window_start, window_end, status)
            VALUES (:n, :t, :s, :e, 'running') RETURNING run_id"""),
            {"n": cfg.pipeline_name, "t": cfg.run_type, "s": window_start, "e": window_end}).scalar())


def finish_run(engine: Engine, run_id: int, status: str, rows_loaded: int | None = None,
               error_message: str | None = None) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE etl.pipeline_run
               SET status = :st, finished_at = now(), rows_loaded = :rl, error_message = :em
             WHERE run_id = :id"""),
            {"st": status, "rl": rows_loaded, "em": (error_message or None) and error_message[:4000],
             "id": run_id})


def fail_run(engine: Engine, run_id: int, exc: BaseException) -> None:
    finish_run(engine, run_id, "failed", None, f"{type(exc).__name__}: {exc}")


@contextmanager
def run_guard(engine: Engine, run_id: int) -> Iterator[None]:
    """Mark the run 'failed' (with the error) if the wrapped block raises, then re-raise."""
    try:
        yield
    except BaseException as exc:
        fail_run(engine, run_id, exc)
        raise


def write_quality_results(engine: Engine, run_id: int, results: Iterable[CheckResult]) -> int:
    rows = [{"r": run_id, "t": r.table_name, "c": r.check_name, "p": bool(r.passed),
             "f": int(r.failing_rows)} for r in results]
    if not rows:
        return 0
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO etl.data_quality_result (run_id, table_name, check_name, passed, failing_rows)
            VALUES (:r, :t, :c, :p, :f)"""), rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Raw landing registration
# ---------------------------------------------------------------------------
def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def register_raw_records(engine: Engine, run_id: int, records: Iterable[RawRecord]) -> dict[str, int]:
    stats = {"api_response_inserted": 0, "api_response_skipped": 0,
             "statcast_file_inserted": 0, "statcast_file_skipped": 0}
    with engine.begin() as conn:
        for r in records:
            if r.source == "statcast":
                n = conn.execute(text("""
                    INSERT INTO raw.statcast_file (run_id, date_from, date_to, storage_path, row_count, checksum)
                    VALUES (:run, :f, :t, :p, :n, :c)
                    ON CONFLICT (date_from, date_to, checksum) DO NOTHING"""),
                    {"run": run_id, "f": r.date_from, "t": r.date_to, "p": _rel(r.path),
                     "n": r.row_count, "c": r.checksum}).rowcount
                stats["statcast_file_inserted" if n else "statcast_file_skipped"] += 1
                continue
            if r.source != "mlb_stats_api":
                continue  # chadwick register is a cached file only
            params = json.dumps(r.request_params, sort_keys=True, default=str)
            exists = conn.execute(text("""
                SELECT 1 FROM raw.api_response
                 WHERE source = :s AND endpoint = :e AND request_params = CAST(:p AS jsonb) LIMIT 1"""),
                {"s": r.source, "e": r.endpoint, "p": params}).scalar()
            if exists and r.from_cache:
                stats["api_response_skipped"] += 1
                continue
            conn.execute(text("""
                INSERT INTO raw.api_response (run_id, source, endpoint, request_params, payload)
                VALUES (:run, :s, :e, CAST(:p AS jsonb), CAST(:body AS jsonb))"""),
                {"run": run_id, "s": r.source, "e": r.endpoint, "p": params,
                 "body": Path(r.path).read_text(encoding="utf-8")})
            stats["api_response_inserted"] += 1
    return stats


# ---------------------------------------------------------------------------
# Staging + upsert
# ---------------------------------------------------------------------------
def _py(v: Any) -> Any:
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)        # 2244.0 -> 2244: valid for INTEGER and NUMERIC targets alike
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return v


def _records(df: pd.DataFrame) -> Iterator[tuple]:
    obj = df.astype(object).where(df.notna(), None)
    for row in obj.itertuples(index=False, name=None):
        yield tuple(_py(v) for v in row)


def _stage(conn: Connection, df: pd.DataFrame, table: str, cols: list[str]) -> str:
    """Create a temp table with the target's column types and COPY ``df`` into it."""
    stg = "stg_" + table.replace(".", "_")
    col_sql = ", ".join(cols)
    conn.exec_driver_sql(f"DROP TABLE IF EXISTS {stg}")
    conn.exec_driver_sql(f"CREATE TEMP TABLE {stg} AS SELECT {col_sql} FROM {table} WITH NO DATA")
    raw = conn.connection.driver_connection           # psycopg 3 connection, same transaction
    with raw.cursor() as cur, cur.copy(f"COPY {stg} ({col_sql}) FROM STDIN") as cp:
        for rec in _records(df[cols]):
            cp.write_row(rec)
    return stg


def upsert(conn: Connection, df: pd.DataFrame, table: str) -> dict[str, int]:
    """Idempotent upsert on the table's primary key. Returns inserted / updated counts."""
    cols, pk = TABLE_COLUMNS[table], PRIMARY_KEYS[table]
    if df.empty:
        return {"inserted": 0, "updated": 0}
    stg = _stage(conn, df, table, cols)
    non_pk = [c for c in cols if c not in pk]
    compare = [c for c in non_pk if c not in AUDIT_COLUMNS.get(table, set())]
    alias = table.split(".")[1]
    set_sql = ", ".join(f"{c} = EXCLUDED.{c}" for c in non_pk)
    if compare:
        where = (f" WHERE ({', '.join(f'{alias}.{c}' for c in compare)}) IS DISTINCT FROM "
                 f"({', '.join(f'EXCLUDED.{c}' for c in compare)})")
        conflict = f"DO UPDATE SET {set_sql}{where}"
    else:
        conflict = "DO NOTHING"
    sql = (f"INSERT INTO {table} AS {alias} ({', '.join(cols)}) "
           f"SELECT {', '.join(cols)} FROM {stg} "
           f"ON CONFLICT ({', '.join(pk)}) {conflict} "
           f"RETURNING (xmax = 0) AS inserted")
    flags = [r[0] for r in conn.exec_driver_sql(sql).fetchall()]
    return {"inserted": sum(flags), "updated": len(flags) - sum(flags)}


def sync_player_team_history(conn: Connection, df: pd.DataFrame, team_id: int, season: int) -> dict[str, int]:
    """Make the team-season's SCD2 rows in the DB equal to ``df`` (logical key
    player_id, team_id, valid_from), preserving history_id of unchanged rows."""
    table = "core.player_team_history"
    cols = TABLE_COLUMNS[table]
    stg = _stage(conn, df, table, cols)
    params = {"team": team_id, "s": date(season, 1, 1), "e": date(season, 12, 31)}
    key_match = "h.player_id = s.player_id AND h.team_id = s.team_id AND h.valid_from = s.valid_from"
    deleted = conn.execute(text(f"""
        DELETE FROM {table} h
         WHERE h.team_id = :team AND h.valid_from BETWEEN :s AND :e
           AND NOT EXISTS (SELECT 1 FROM {stg} s WHERE {key_match})"""), params).rowcount
    updated = conn.exec_driver_sql(f"""
        UPDATE {table} h
           SET roster_status = s.roster_status, jersey_number = s.jersey_number,
               valid_to = s.valid_to, is_current = s.is_current
          FROM {stg} s
         WHERE {key_match}
           AND (h.roster_status, h.jersey_number, h.valid_to, h.is_current)
               IS DISTINCT FROM (s.roster_status, s.jersey_number, s.valid_to, s.is_current)""").rowcount
    inserted = conn.exec_driver_sql(f"""
        INSERT INTO {table} ({', '.join(cols)})
        SELECT {', '.join('s.' + c for c in cols)} FROM {stg} s
         WHERE NOT EXISTS (SELECT 1 FROM {table} h WHERE {key_match})""").rowcount
    return {"inserted": inserted, "updated": updated, "deleted": deleted}


def load_core_tables(engine: Engine, frames: dict[str, pd.DataFrame], team_id: int,
                     season: int) -> dict[str, dict[str, int]]:
    """Load every core table in FK order inside ONE transaction (all or nothing)."""
    stats: dict[str, dict[str, int]] = {}
    with engine.begin() as conn:
        for table in LOAD_ORDER:
            df = frames[table]
            if table == "core.player_team_history":
                stats[table] = sync_player_team_history(conn, df, team_id, season)
            else:
                stats[table] = upsert(conn, df, table)
            log.info("%s: %s", table, stats[table])
    return stats


def rows_loaded(stats: dict[str, dict[str, int]]) -> int:
    return int(sum(s.get("inserted", 0) + s.get("updated", 0) for s in stats.values()))


def refresh_mart(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.exec_driver_sql("REFRESH MATERIALIZED VIEW mart.pitcher_arsenal_season")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------
def _iso(v: Any) -> Any:
    if isinstance(v, (pd.Timestamp, datetime)):
        return v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    return v


def write_csv(df: pd.DataFrame, path: Path, columns: list[str]) -> int:
    """UTF-8, header, ISO-8601 dates, column order = table order."""
    out = df[columns].copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]) or out[c].dtype == object:
            out[c] = out[c].map(_iso)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    return len(out)


def export_table_from_db(engine: Engine, table: str, path: Path, order_by: str) -> int:
    """Export a metadata table exactly as stored (JSONB serialised as text)."""
    with engine.connect() as conn:
        meta = conn.execute(text("""
            SELECT column_name, data_type FROM information_schema.columns
             WHERE table_schema = :s AND table_name = :t ORDER BY ordinal_position"""),
            dict(zip(("s", "t"), table.split(".")))).fetchall()
        select = ", ".join(f"{c}::text AS {c}" if t == "jsonb" else c for c, t in meta)
        df = pd.read_sql(text(f"SELECT {select} FROM {table} ORDER BY {order_by}"), conn)
    return write_csv(df, path, [c for c, _ in meta])


def count_db_rows(engine: Engine, table: str) -> int:
    with engine.connect() as conn:
        return int(conn.exec_driver_sql(f"SELECT count(*) FROM {table}").scalar())


def count_db_rows_matching(engine: Engine, table: str, df: pd.DataFrame, keys: list[str]) -> int:
    """How many of ``df``'s keys exist in ``table`` (CSV <-> DB consistency)."""
    if df.empty:
        return 0
    with engine.begin() as conn:
        stg = "stg_keys"
        conn.exec_driver_sql(f"DROP TABLE IF EXISTS {stg}")
        conn.exec_driver_sql(f"CREATE TEMP TABLE {stg} AS SELECT {', '.join(keys)} FROM {table} WITH NO DATA")
        raw = conn.connection.driver_connection
        with raw.cursor() as cur, cur.copy(f"COPY {stg} ({', '.join(keys)}) FROM STDIN") as cp:
            for rec in _records(df[keys].drop_duplicates()):
                cp.write_row(rec)
        on = " AND ".join(f"t.{k} = k.{k}" for k in keys)
        return int(conn.exec_driver_sql(
            f"SELECT count(*) FROM {table} t JOIN {stg} k ON {on}").scalar())
