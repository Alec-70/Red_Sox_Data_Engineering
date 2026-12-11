"""Collection layer: rate-limited, retried, cached downloads from MLB Stats API,
Baseball Savant (via pybaseball) and the Chadwick register.

Every download is written to ``data/raw/`` first. Callers get back a
``RawRecord`` describing where the payload lives so the load layer can
register it in ``raw.api_response`` / ``raw.statcast_file``.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import requests
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from .config import MLB_STATS_API, PipelineConfig

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Raw record bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class RawRecord:
    """One raw artefact on disk, ready to be registered in the raw schema."""

    source: str                     # 'mlb_stats_api' | 'statcast' | 'chadwick'
    endpoint: str                   # templated endpoint, e.g. '/api/v1.1/game/{gamePk}/feed/live'
    request_params: dict[str, Any]
    path: Path
    from_cache: bool
    date_from: date | None = None   # statcast only
    date_to: date | None = None     # statcast only
    row_count: int | None = None    # statcast only
    checksum: str | None = None     # statcast only


@dataclass
class CollectReport:
    records: list[RawRecord] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)   # key -> error message
    n_requests: int = 0
    n_cache_hits: int = 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# HTTP client with rate limit + timeout + exponential backoff
# ---------------------------------------------------------------------------
class RateLimiter:
    """Allow at most ``rate`` calls per second (minimum spacing between calls)."""

    def __init__(self, rate: float) -> None:
        self.min_interval = 1.0 / rate if rate > 0 else 0.0
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self._last + self.min_interval - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            self._last = time.monotonic()


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return True
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class MlbApiClient:
    """Thin JSON client for statsapi.mlb.com."""

    def __init__(self, cfg: PipelineConfig, session: requests.Session | None = None) -> None:
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "redsox-pipeline/0.1 (portfolio project)"})
        self.limiter = RateLimiter(cfg.max_requests_per_second)
        self.n_requests = 0

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict:
        self.limiter.wait()
        self.n_requests += 1
        resp = self.session.get(
            MLB_STATS_API + path, params=params, timeout=self.cfg.request_timeout_s
        )
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# Cached JSON fetch
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    tmp.replace(path)  # atomic: a crash never leaves a half-written cache file


def fetch_json_cached(
    client: MlbApiClient,
    cache_path: Path,
    endpoint_template: str,
    path: str,
    params: dict[str, Any] | None,
    force: bool,
    report: CollectReport,
) -> dict:
    """Return the payload from ``cache_path`` if present, else download and cache it."""
    if cache_path.exists() and not force:
        report.n_cache_hits += 1
        payload = _read_json(cache_path)
        from_cache = True
    else:
        payload = client.get_json(path, params)
        report.n_requests += 1
        _write_json(cache_path, payload)
        from_cache = False
    report.records.append(
        RawRecord(
            source="mlb_stats_api",
            endpoint=endpoint_template,
            request_params={"path": path, **(params or {})},
            path=cache_path,
            from_cache=from_cache,
        )
    )
    return payload


# ---------------------------------------------------------------------------
# MLB Stats API endpoints
# ---------------------------------------------------------------------------
def fetch_teams(client: MlbApiClient, cfg: PipelineConfig, report: CollectReport) -> dict:
    params = {"sportId": 1, "season": cfg.season}
    return fetch_json_cached(
        client, cfg.raw_dir / "mlb" / f"teams_{cfg.season}.json",
        "/api/v1/teams", "/api/v1/teams", params, cfg.force_refresh, report,
    )


def fetch_schedule(client: MlbApiClient, cfg: PipelineConfig, report: CollectReport) -> dict:
    params = {"sportId": 1, "teamId": cfg.team_id, "season": cfg.season, "gameType": "R"}
    # An in-progress season's schedule changes daily, so incremental runs refetch it.
    force = cfg.force_refresh or cfg.run_type == "incremental"
    return fetch_json_cached(
        client, cfg.raw_dir / "mlb" / f"schedule_{cfg.team_id}_{cfg.season}.json",
        "/api/v1/schedule", "/api/v1/schedule", params, force, report,
    )


def fetch_game_feeds(
    client: MlbApiClient, cfg: PipelineConfig, game_pks: Iterable[int], report: CollectReport
) -> dict[int, dict]:
    """Download every game feed; a single failing game is recorded, not raised."""
    feeds: dict[int, dict] = {}
    for pk in game_pks:
        path = f"/api/v1.1/game/{pk}/feed/live"
        try:
            feeds[pk] = fetch_json_cached(
                client, cfg.raw_dir / "mlb" / "feed" / f"{pk}.json",
                "/api/v1.1/game/{gamePk}/feed/live", path, None, cfg.force_refresh, report,
            )
        except Exception as exc:  # noqa: BLE001 - we want to keep going
            log.warning("feed download failed for game_pk=%s: %s", pk, exc)
            report.failures[f"feed:{pk}"] = f"{type(exc).__name__}: {exc}"
    return feeds


def fetch_roster_snapshots(
    client: MlbApiClient, cfg: PipelineConfig, dates: Iterable[date], report: CollectReport
) -> dict[date, dict]:
    """Daily 40-man roster snapshots used to build the SCD2 history."""
    out: dict[date, dict] = {}
    for d in dates:
        params = {"rosterType": "40Man", "date": d.isoformat()}
        path = f"/api/v1/teams/{cfg.team_id}/roster"
        try:
            out[d] = fetch_json_cached(
                client, cfg.raw_dir / "mlb" / "roster" / f"{cfg.team_id}_{d.isoformat()}.json",
                "/api/v1/teams/{teamId}/roster", path, params, cfg.force_refresh, report,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("roster download failed for %s: %s", d, exc)
            report.failures[f"roster:{d.isoformat()}"] = f"{type(exc).__name__}: {exc}"
    return out


def fetch_people(
    client: MlbApiClient, cfg: PipelineConfig, person_ids: Iterable[int],
    report: CollectReport, batch_size: int = 100,
) -> list[dict]:
    """Fetch player bios in batches; each batch is cached under a hash of its ids."""
    ids = sorted({int(i) for i in person_ids})
    people: list[dict] = []
    for i in range(0, len(ids), batch_size):
        batch = ids[i:i + batch_size]
        key = hashlib.sha1(",".join(map(str, batch)).encode()).hexdigest()[:16]
        params = {"personIds": ",".join(map(str, batch))}
        try:
            payload = fetch_json_cached(
                client, cfg.raw_dir / "mlb" / "people" / f"people_{key}.json",
                "/api/v1/people", "/api/v1/people", params, cfg.force_refresh, report,
            )
            people.extend(payload.get("people", []))
        except Exception as exc:  # noqa: BLE001
            log.warning("people download failed for batch %s: %s", key, exc)
            report.failures[f"people:{key}"] = f"{type(exc).__name__}: {exc}"
    return people


# ---------------------------------------------------------------------------
# Statcast (pybaseball) and Chadwick register
# ---------------------------------------------------------------------------
def date_chunks(start: date, end: date, days: int) -> list[tuple[date, date]]:
    """Split [start, end] into consecutive inclusive chunks of at most ``days`` days."""
    chunks = []
    cur = start
    while cur <= end:
        stop = min(cur + timedelta(days=days - 1), end)
        chunks.append((cur, stop))
        cur = stop + timedelta(days=1)
    return chunks


@contextlib.contextmanager
def _quiet():
    """Silence pybaseball's progress bars and chatty prints."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


SAVANT_CSV_URL = "https://baseballsavant.mlb.com/statcast_search/csv"


class SavantClient:
    """Baseball Savant ``statcast_search/csv`` client (the endpoint pybaseball wraps).

    We call it directly because ``pybaseball.statcast(team=...)`` hard-codes
    ``player_type=pitcher``: it only returns pitches *thrown by* that team, i.e.
    half of every game. Querying ``team=X`` and ``opponent=X`` covers both halves.
    """

    def __init__(self, cfg: PipelineConfig, session: requests.Session | None = None) -> None:
        self.cfg = cfg
        self.session = session or requests.Session()
        self.limiter = RateLimiter(cfg.max_requests_per_second)

    @retry(
        retry=retry_if_exception(_is_retryable),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def search(self, start: date, end: date, **filters: str) -> pd.DataFrame:
        params = {
            "all": "true", "type": "details", "player_type": "pitcher",
            "hfGT": "R|",                                   # regular season only
            "game_date_gt": start.isoformat(), "game_date_lt": end.isoformat(),
            "min_pitches": 0, "min_results": 0, "min_abs": 0,
            "group_by": "name", "sort_col": "pitches", "sort_order": "desc",
            **filters,
        }
        self.limiter.wait()
        resp = self.session.get(SAVANT_CSV_URL, params=params, timeout=120)
        resp.raise_for_status()
        text = resp.content.decode("utf-8-sig")             # explicit: player names have accents
        if not text.strip():
            return pd.DataFrame()
        return pd.read_csv(io.StringIO(text), low_memory=False)


def fetch_statcast(cfg: PipelineConfig, start: date, end: date, report: CollectReport,
                   client: SavantClient | None = None) -> pd.DataFrame:
    """Download Statcast pitch data in weekly chunks, filtered server-side to one team.

    Each chunk = two Savant queries (team pitching + team batting), concatenated and
    cached as one Parquet file; ``raw.statcast_file`` gets its path + checksum.
    """
    client = client or SavantClient(cfg)
    frames = []
    for c_start, c_end in date_chunks(start, end, cfg.statcast_chunk_days):
        path = cfg.raw_dir / "statcast" / f"statcast_{cfg.team_abbr}_{c_start}_{c_end}.parquet"
        from_cache = path.exists() and not cfg.force_refresh
        try:
            if from_cache:
                df = pd.read_parquet(path)
                report.n_cache_hits += 1
            else:
                halves = [client.search(c_start, c_end, team=cfg.team_abbr),
                          client.search(c_start, c_end, opponent=cfg.team_abbr)]
                report.n_requests += 2
                halves = [h for h in halves if len(h)]
                df = pd.concat(halves, ignore_index=True) if halves else pd.DataFrame()
                path.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(path, index=False)
        except Exception as exc:  # noqa: BLE001
            log.warning("statcast download failed for %s..%s: %s", c_start, c_end, exc)
            report.failures[f"statcast:{c_start}_{c_end}"] = f"{type(exc).__name__}: {exc}"
            continue
        report.records.append(
            RawRecord(
                source="statcast", endpoint="pybaseball.statcast",
                request_params={"start_dt": str(c_start), "end_dt": str(c_end), "team": cfg.team_abbr},
                path=path, from_cache=from_cache, date_from=c_start, date_to=c_end,
                row_count=len(df), checksum=sha256_file(path),
            )
        )
        frames.append(df)
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_chadwick(cfg: PipelineConfig, report: CollectReport) -> pd.DataFrame:
    """Chadwick register (cross-source player id map), cached as Parquet."""
    path = cfg.raw_dir / "chadwick" / "chadwick_register.parquet"
    if path.exists() and not cfg.force_refresh:
        report.n_cache_hits += 1
        return pd.read_parquet(path)
    from pybaseball import chadwick_register

    with _quiet():
        df = chadwick_register()
    report.n_requests += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def read_cached_roster_snapshots(cfg: PipelineConfig) -> dict[date, dict]:
    """All roster snapshots of the team-season already on disk.

    The SCD2 history is rebuilt from the full set (not just this run's window),
    so the result is deterministic no matter how the season was split into runs.
    """
    out: dict[date, dict] = {}
    for p in sorted((cfg.raw_dir / "mlb" / "roster").glob(f"{cfg.team_id}_{cfg.season}-*.json")):
        out[date.fromisoformat(p.stem.split("_", 1)[1])] = _read_json(p)
    return out
