"""Central configuration for the Red Sox collect/clean/load pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MLB_STATS_API = "https://statsapi.mlb.com"
RED_SOX_TEAM_ID = 111
RED_SOX_ABBR = "BOS"


@dataclass
class PipelineConfig:
    """Run parameters. Everything a run depends on is declared here."""

    season: int = 2025
    window_start: date | None = None          # None -> first game of season
    window_end: date | None = None            # None -> last game of season
    run_type: str = "backfill"                # 'backfill' | 'incremental'
    force_refresh: bool = False               # re-download even if a raw cache exists
    team_id: int = RED_SOX_TEAM_ID
    team_abbr: str = RED_SOX_ABBR
    pipeline_name: str = "redsox_collect_clean_load"
    max_requests_per_second: float = 5.0
    request_timeout_s: float = 30.0
    statcast_chunk_days: int = 7
    project_root: Path = field(default=PROJECT_ROOT)

    def __post_init__(self) -> None:
        if self.run_type not in ("backfill", "incremental"):
            raise ValueError(f"run_type must be 'backfill' or 'incremental', got {self.run_type!r}")
        if self.window_start and self.window_end and self.window_start > self.window_end:
            raise ValueError("window_start must be <= window_end")

    # ---- paths -------------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def clean_dir(self) -> Path:
        return self.project_root / "data" / "clean"

    @property
    def schema_sql_path(self) -> Path:
        return self.project_root / "sql" / "schema.sql"


def get_database_url() -> str:
    """Read DATABASE_URL from the project .env (never hard-coded)."""
    load_dotenv(PROJECT_ROOT / ".env")
    url = os.getenv("DATABASE_URL")
    if not url or "<your_password>" in url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Copy .env.example to .env and fill in the password."
        )
    return url
