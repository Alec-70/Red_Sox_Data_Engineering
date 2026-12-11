-- =====================================================================
-- Red Sox Player Data Platform — PostgreSQL schema
-- Layers: raw (landing) -> core (dimensional model) -> mart (analytics)
--         plus etl (pipeline metadata), ml (model outputs), biomech
-- =====================================================================

CREATE SCHEMA IF NOT EXISTS etl;
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS core;
CREATE SCHEMA IF NOT EXISTS ml;
CREATE SCHEMA IF NOT EXISTS biomech;
CREATE SCHEMA IF NOT EXISTS mart;

-- ---------------------------------------------------------------------
-- ETL metadata: every load is traceable to a pipeline run
-- ---------------------------------------------------------------------
CREATE TABLE etl.pipeline_run (
    run_id          BIGSERIAL PRIMARY KEY,
    pipeline_name   TEXT        NOT NULL,          -- e.g. 'statcast_daily'
    run_type        TEXT        NOT NULL CHECK (run_type IN ('backfill', 'incremental')),
    window_start    DATE,
    window_end      DATE,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    status          TEXT        NOT NULL DEFAULT 'running'
                    CHECK (status IN ('running', 'success', 'failed')),
    rows_loaded     INTEGER,
    error_message   TEXT
);

CREATE TABLE etl.data_quality_result (
    check_id        BIGSERIAL PRIMARY KEY,
    run_id          BIGINT      NOT NULL REFERENCES etl.pipeline_run(run_id),
    table_name      TEXT        NOT NULL,
    check_name      TEXT        NOT NULL,          -- e.g. 'release_speed_in_range'
    passed          BOOLEAN     NOT NULL,
    failing_rows    INTEGER     DEFAULT 0,
    checked_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- RAW: store source payloads unchanged so they can be re-parsed later
-- ---------------------------------------------------------------------
CREATE TABLE raw.api_response (
    response_id     BIGSERIAL PRIMARY KEY,
    run_id          BIGINT      REFERENCES etl.pipeline_run(run_id),
    source          TEXT        NOT NULL,          -- 'mlb_stats_api'
    endpoint        TEXT        NOT NULL,          -- '/api/v1/game/{gamePk}/feed/live'
    request_params  JSONB,
    payload         JSONB       NOT NULL,
    fetched_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE raw.statcast_file (
    file_id         BIGSERIAL PRIMARY KEY,
    run_id          BIGINT      REFERENCES etl.pipeline_run(run_id),
    date_from       DATE        NOT NULL,
    date_to         DATE        NOT NULL,
    storage_path    TEXT        NOT NULL,          -- path to Parquet/CSV in object storage
    row_count       INTEGER,
    checksum        TEXT,                          -- detect duplicate downloads
    fetched_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (date_from, date_to, checksum)
);

-- ---------------------------------------------------------------------
-- CORE: dimensions
-- ---------------------------------------------------------------------
CREATE TABLE core.dim_team (
    team_id         INTEGER PRIMARY KEY,           -- MLB team id (Red Sox = 111)
    abbreviation    TEXT    NOT NULL,
    team_name       TEXT    NOT NULL,
    league          TEXT,
    division        TEXT
);

CREATE TABLE core.dim_venue (
    venue_id        INTEGER PRIMARY KEY,           -- MLB venue id
    venue_name      TEXT    NOT NULL,
    city            TEXT,
    roof_type       TEXT
);

-- One row per player; cross-source IDs live here (from Chadwick register)
CREATE TABLE core.dim_player (
    player_id       INTEGER PRIMARY KEY,           -- MLBAM id = canonical key
    fangraphs_id    TEXT    UNIQUE,
    bbref_id        TEXT    UNIQUE,
    retro_id        TEXT    UNIQUE,
    full_name       TEXT    NOT NULL,
    birth_date      DATE,
    bats            CHAR(1) CHECK (bats   IN ('L', 'R', 'S')),
    throws          CHAR(1) CHECK (throws IN ('L', 'R', 'S')),
    primary_position TEXT,
    mlb_debut_date  DATE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Roster history as SCD Type 2: tracks call-ups, trades, IL stints
CREATE TABLE core.player_team_history (
    history_id      BIGSERIAL PRIMARY KEY,
    player_id       INTEGER NOT NULL REFERENCES core.dim_player(player_id),
    team_id         INTEGER NOT NULL REFERENCES core.dim_team(team_id),
    roster_status   TEXT    NOT NULL,              -- 'active', '10-day IL', 'minors', ...
    jersey_number   TEXT,
    valid_from      DATE    NOT NULL,
    valid_to        DATE,                          -- NULL = current
    is_current      BOOLEAN NOT NULL DEFAULT TRUE,
    CHECK (valid_to IS NULL OR valid_to >= valid_from)
);
CREATE INDEX ON core.player_team_history (player_id, valid_from);

CREATE TABLE core.dim_pitch_type (
    pitch_type_code TEXT PRIMARY KEY,              -- 'FF', 'SL', 'CH', ...
    pitch_type_name TEXT NOT NULL,                 -- 'Four-Seam Fastball'
    pitch_family    TEXT NOT NULL                  -- 'fastball', 'breaking', 'offspeed'
);

CREATE TABLE core.dim_game (
    game_pk         INTEGER PRIMARY KEY,           -- MLB game id
    game_date       DATE    NOT NULL,
    season          SMALLINT NOT NULL,
    game_type       CHAR(1) NOT NULL,              -- 'R' regular, 'P' postseason, 'S' spring
    home_team_id    INTEGER NOT NULL REFERENCES core.dim_team(team_id),
    away_team_id    INTEGER NOT NULL REFERENCES core.dim_team(team_id),
    venue_id        INTEGER REFERENCES core.dim_venue(venue_id),
    status          TEXT    NOT NULL,              -- 'Final', 'Postponed', ...
    home_score      SMALLINT,
    away_score      SMALLINT,
    innings_played  SMALLINT,
    CHECK (home_team_id <> away_team_id)
);
CREATE INDEX ON core.dim_game (season, game_date);

-- ---------------------------------------------------------------------
-- CORE: facts
-- ---------------------------------------------------------------------
-- Grain: one row per plate appearance
CREATE TABLE core.fact_plate_appearance (
    game_pk         INTEGER  NOT NULL REFERENCES core.dim_game(game_pk),
    at_bat_index    SMALLINT NOT NULL,             -- order within the game
    batter_id       INTEGER  NOT NULL REFERENCES core.dim_player(player_id),
    pitcher_id      INTEGER  NOT NULL REFERENCES core.dim_player(player_id),
    batting_team_id INTEGER  NOT NULL REFERENCES core.dim_team(team_id),
    inning          SMALLINT NOT NULL,
    half_inning     TEXT     NOT NULL CHECK (half_inning IN ('top', 'bottom')),
    outs_before     SMALLINT NOT NULL CHECK (outs_before BETWEEN 0 AND 2),
    runners_before  TEXT,                          -- base state, e.g. '1_3' for 1st & 3rd
    event_type      TEXT,                          -- 'single', 'strikeout', 'walk', ...
    rbi             SMALLINT DEFAULT 0,
    pitch_count     SMALLINT,
    PRIMARY KEY (game_pk, at_bat_index)
);
CREATE INDEX ON core.fact_plate_appearance (batter_id);
CREATE INDEX ON core.fact_plate_appearance (pitcher_id);

-- Grain: one row per pitch (Statcast). For full-league data, consider
-- partitioning this table by season.
CREATE TABLE core.fact_pitch (
    game_pk         INTEGER  NOT NULL,
    at_bat_index    SMALLINT NOT NULL,
    pitch_number    SMALLINT NOT NULL,             -- within the plate appearance
    pitcher_id      INTEGER  NOT NULL REFERENCES core.dim_player(player_id),
    batter_id       INTEGER  NOT NULL REFERENCES core.dim_player(player_id),
    pitch_type_code TEXT     REFERENCES core.dim_pitch_type(pitch_type_code),
    balls           SMALLINT NOT NULL CHECK (balls BETWEEN 0 AND 3),
    strikes         SMALLINT NOT NULL CHECK (strikes BETWEEN 0 AND 2),
    -- release & movement
    release_speed   NUMERIC(4,1),                  -- mph
    release_spin_rate INTEGER,                     -- rpm
    spin_axis       SMALLINT,                      -- degrees
    release_extension NUMERIC(4,2),                -- ft
    release_pos_x   NUMERIC(5,2),
    release_pos_z   NUMERIC(5,2),
    pfx_x           NUMERIC(5,2),                  -- horizontal break, ft
    pfx_z           NUMERIC(5,2),                  -- induced vertical break, ft
    -- location
    plate_x         NUMERIC(5,2),
    plate_z         NUMERIC(5,2),
    sz_top          NUMERIC(4,2),
    sz_bot          NUMERIC(4,2),
    zone            SMALLINT,
    -- outcome
    description     TEXT,                          -- 'called_strike', 'hit_into_play', ...
    launch_speed    NUMERIC(4,1),                  -- exit velocity, mph
    launch_angle    NUMERIC(5,1),
    hit_distance    SMALLINT,
    bb_type         TEXT,                          -- 'ground_ball', 'line_drive', ...
    loaded_run_id   BIGINT REFERENCES etl.pipeline_run(run_id),
    PRIMARY KEY (game_pk, at_bat_index, pitch_number),
    FOREIGN KEY (game_pk, at_bat_index)
        REFERENCES core.fact_plate_appearance(game_pk, at_bat_index),
    CHECK (release_speed IS NULL OR release_speed BETWEEN 30 AND 110)
);
CREATE INDEX ON core.fact_pitch (pitcher_id, pitch_type_code);
CREATE INDEX ON core.fact_pitch (batter_id);

-- ---------------------------------------------------------------------
-- ML: model registry and predictions (for "model output" visualizations)
-- ---------------------------------------------------------------------
CREATE TABLE ml.model_version (
    model_version_id SERIAL PRIMARY KEY,
    model_name      TEXT        NOT NULL,          -- 'xba_gbm'
    version         TEXT        NOT NULL,
    target          TEXT        NOT NULL,          -- what it predicts
    training_window daterange,
    hyperparams     JSONB,
    eval_metrics    JSONB,                         -- {"log_loss": 0.41, "auc": 0.78}
    trained_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (model_name, version)
);

CREATE TABLE ml.pitch_prediction (
    model_version_id INTEGER  NOT NULL REFERENCES ml.model_version(model_version_id),
    game_pk          INTEGER  NOT NULL,
    at_bat_index     SMALLINT NOT NULL,
    pitch_number     SMALLINT NOT NULL,
    predicted_value  NUMERIC(6,4) NOT NULL,
    predicted_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (model_version_id, game_pk, at_bat_index, pitch_number),
    FOREIGN KEY (game_pk, at_bat_index, pitch_number)
        REFERENCES core.fact_pitch(game_pk, at_bat_index, pitch_number)
);

-- ---------------------------------------------------------------------
-- BIOMECH: motion-capture time series (e.g. OpenBiomechanics Project).
-- Athletes are anonymized and NOT linked to dim_player on purpose.
-- ---------------------------------------------------------------------
CREATE TABLE biomech.dim_athlete (
    athlete_id      TEXT PRIMARY KEY,              -- source's anonymized id
    playing_level   TEXT,                          -- 'college', 'pro', ...
    handedness      CHAR(1) CHECK (handedness IN ('L', 'R')),
    height_m        NUMERIC(4,2),
    mass_kg         NUMERIC(5,1)
);

CREATE TABLE biomech.session (
    session_id      TEXT PRIMARY KEY,
    athlete_id      TEXT NOT NULL REFERENCES biomech.dim_athlete(athlete_id),
    session_date    DATE,
    capture_hz      SMALLINT NOT NULL              -- sampling rate
);

CREATE TABLE biomech.trial (
    trial_id        TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES biomech.session(session_id),
    movement_type   TEXT NOT NULL CHECK (movement_type IN ('pitch', 'swing')),
    pitch_type      TEXT,
    pitch_speed_mph NUMERIC(4,1),
    release_frame   INTEGER                        -- anchor for time alignment
);

-- Catalog of signals so the time-series table stays narrow
CREATE TABLE biomech.dim_signal (
    signal_id       SMALLSERIAL PRIMARY KEY,
    signal_name     TEXT NOT NULL UNIQUE,          -- 'shoulder_internal_rotation_velo'
    body_segment    TEXT,
    unit            TEXT NOT NULL                  -- 'deg/s', 'N*m'
);

-- Long format: one row per (trial, frame, signal)
CREATE TABLE biomech.timeseries (
    trial_id        TEXT     NOT NULL REFERENCES biomech.trial(trial_id),
    frame           INTEGER  NOT NULL,
    signal_id       SMALLINT NOT NULL REFERENCES biomech.dim_signal(signal_id),
    time_from_release_s NUMERIC(7,4) NOT NULL,     -- 0 = ball release
    value           DOUBLE PRECISION,
    PRIMARY KEY (trial_id, signal_id, frame)
);

-- ---------------------------------------------------------------------
-- MART: analytics-ready tables for dashboards
-- ---------------------------------------------------------------------
CREATE MATERIALIZED VIEW mart.pitcher_arsenal_season AS
SELECT
    p.pitcher_id,
    g.season,
    p.pitch_type_code,
    COUNT(*)                                        AS pitches,
    ROUND(AVG(p.release_speed), 1)                  AS avg_velo,
    ROUND(AVG(p.release_spin_rate))                 AS avg_spin,
    ROUND(AVG(p.pfx_x) * 12, 1)                     AS avg_h_break_in,
    ROUND(AVG(p.pfx_z) * 12, 1)                     AS avg_ivb_in,
    ROUND(AVG(CASE WHEN p.description IN
          ('swinging_strike', 'swinging_strike_blocked')
          THEN 1.0 ELSE 0 END), 3)                  AS whiff_rate_all_pitches,
    ROUND(AVG(p.launch_speed), 1)                   AS avg_exit_velo_allowed
FROM core.fact_pitch p
JOIN core.dim_game g USING (game_pk)
WHERE g.game_type = 'R'
GROUP BY p.pitcher_id, g.season, p.pitch_type_code;

CREATE UNIQUE INDEX ON mart.pitcher_arsenal_season (pitcher_id, season, pitch_type_code);
