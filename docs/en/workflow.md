# Red Sox Player Data Platform · Collect / Clean / Load Workflow


> Notebook: `notebooks/01_collect_clean_load.ipynb`; reusable code: `src/redsox_pipeline/`; database schema: `sql/schema.sql` (read-only).

---

## 1. Project overview

**Goal**: collect Red Sox (MLB team id = 111) regular-season plate-appearance-level and pitch-level data from three external sources, clean it into a dimensional model that matches `sql/schema.sql` exactly, and load it into PostgreSQL, while guaranteeing traceability (every run has a `run_id`), reproducibility (re-running the same window yields the same result), and verifiability (data quality check results are stored in the database).

**Data scope**

| Item | Value |
|---|---|
| Team | All games in which the Red Sox (111) took part, **including opposing players** |
| Game type | Regular season (`gameType = R`); only games that were actually completed (`codedGameState = F`) are kept |
| Season | Parameter `SEASON`, default 2025 |
| Time window | Parameters `WINDOW_START` / `WINDOW_END`; empty means the whole season |

**Inputs**

| Source | Endpoint | Purpose |
|---|---|---|
| MLB Stats API | `/api/v1/teams?sportId=1&season=` | 30 teams → `dim_team` |
| | `/api/v1/schedule?sportId=1&teamId=111&season=&gameType=R` | Schedule, game status |
| | `/api/v1.1/game/{gamePk}/feed/live` | Plate appearances, games, venues, player bios |
| | `/api/v1/teams/111/roster?rosterType=40Man&date=` | Daily 40-man roster snapshots → SCD2 |
| | `/api/v1/people?personIds=` | Backfill players missing from the feed |
| Baseball Savant | `statcast_search/csv` (`team=BOS` + `opponent=BOS`, weekly) | Pitch-level Statcast → `fact_pitch` |
| Chadwick register | `pybaseball.chadwick_register()` | MLBAM ↔ FanGraphs / BBRef / Retrosheet ID mapping |

**Outputs**

* PostgreSQL: `etl.pipeline_run`, `etl.data_quality_result`, `raw.api_response`, `raw.statcast_file`, `core.dim_team`, `core.dim_venue`, `core.dim_player`, `core.dim_pitch_type`, `core.dim_game`, `core.player_team_history`, `core.fact_plate_appearance`, `core.fact_pitch`, plus a refresh of `mart.pitcher_arsenal_season`.
* Files: `data/raw/` (raw JSON / Parquet cache), `data/clean/{schema}.{table}.csv` (one file per table).

---

## 2. Overall workflow

```mermaid
flowchart TD
    A["0. Configuration<br/>SEASON / window / run_type / FORCE_REFRESH"] --> B["1. Database preparation<br/>create database redsox · run schema.sql if needed<br/>fetch schedule to fix the window · write pipeline_run=running"]
    B --> C["2. Collect<br/>rate limit + timeout + exponential backoff<br/>write to data/raw/ first"]
    C --> D["3. Clean<br/>types/precision · dedup · Final filter<br/>index alignment · derived fields · SCD2"]
    D --> E{"4. Quality checks<br/>any blocking failure?"}
    E -- Yes --> F["pipeline_run=failed<br/>do not load, stop"]
    E -- No --> G["5. Export CSV<br/>data/clean/{schema}.{table}.csv"]
    G --> H["6. Load<br/>register raw.* · single-transaction upsert core.*<br/>REFRESH mart · pipeline_run=success"]
    H --> I["7. Verify<br/>row counts · CSV=DB · idempotent reload · pitch-mix example"]
    H -. exception at any step .-> F
```

| Step | What it does | Output | Tables written |
|---|---|---|---|
| 0 Configuration | Parameters are declared together in the first cell; environment variables `REDSOX_*` can override them, which makes unattended execution via `nbconvert` easy | `PipelineConfig` | — |
| 0a Environment | If the kernel is not 3.11, conda automatically creates a temporary environment in `.venv-py311/` and registers the kernel `redsox-py311`; under a 3.11 kernel it silently runs `pip install -r requirements.txt` | Runnable environment | — |
| 1 Database preparation | Connects to the `postgres` maintenance database and automatically runs `CREATE DATABASE redsox`; checks whether all schema objects exist: none → run `schema.sql` in a single transaction, all → skip, some → raise an error; fetches the schedule to fix the window; inserts a `running` record | `run_id` | `etl.pipeline_run` |
| 2 Collect | Teams, schedule, per-game feeds, daily roster snapshots, Statcast (two queries per week), Chadwick. Everything is cached in `data/raw/` first; existing cache is skipped by default. A single-game failure is only recorded and does not abort the run | Raw JSON / Parquet, `CollectReport` (request count, cache hits, failure list) | (registered in step 6) |
| 3 Clean | See the decision table in section 4; primary-key dedup, Final filter, index mapping, deriving `half_inning/outs_before/runners_before`, pitch-type mapping, CHECK filtering, Chadwick mapping, backfilling missing players, SCD2 | 8 DataFrames matching the table structures | — |
| 4 Quality checks | About 100 checks (see 2.1); all are written to the results table; on any blocking failure the run is marked `failed` and stops | Check results | `etl.data_quality_result` |
| 5 Export CSV | One CSV per core table: UTF-8, with header, ISO 8601 dates, column order identical to the table | `data/clean/core.*.csv` | — |
| 6 Load | Registers raw files; upserts the 8 core tables in foreign-key order within **one transaction**; refreshes the materialized view; updates `success / finished_at / rows_loaded`; then exports CSVs of `etl.*` and `raw.*` from the database | Database data | `raw.api_response`, `raw.statcast_file`, `core.*`, `mart.pitcher_arsenal_season`, `etl.pipeline_run` |
| 7 Verify | Row count per table; CSV row count equals the number of database rows with the matching primary keys; load the same batch again and assert 0 rows changed; this run's record; Red Sox starting pitchers' pitch mix | Verification tables | — |

### 2.1 Data quality checklist

`etl.data_quality_result` has no severity column, so the severity is encoded as a prefix of `check_name`: `blocking:...` / `warning:...`.

| Check | Severity | Rationale |
|---|---|---|
| `pk_unique` (8 core tables) | Blocking | Duplicate primary keys make the upsert fail or silently overwrite |
| `not_null:{col}` (all NOT NULL columns) | Blocking | Loading would inevitably violate the constraint |
| `fk:...` (game → team/venue, plate appearance/pitch → player/game/pitch type, pitch → plate appearance, roster → player/team) | Blocking | A foreign-key violation rolls back the whole transaction; catching it early gives a clearer cause |
| `range:...` (`release_speed` 30–110, `balls` 0–3, `strikes` 0–2, `outs_before` 0–2, and NUMERIC precision limits) | Blocking | Matches the schema CHECKs / precision; still out of range after cleaning means the cleaning logic has a bug |
| `allowed_values:half_inning / bats / throws` | Blocking | Corresponds to CHECK constraints |
| `home_ne_away`, `valid_to_ge_valid_from`, `one_current_row_per_player_team` | Blocking | The first two correspond to CHECK constraints; the third is the basic SCD2 invariant |
| `at_bat_alignment_batter_matches_pa` | Blocking | The batter of each pitch's plate appearance must match; a mismatch means the index mapping is wrong and the data is shifted wholesale |
| `statcast_vs_feed_pitch_count_per_game` | Warning | Statcast occasionally has tracking gaps; differences are acceptable but must be visible |
| `runners_before_matches_statcast_first_pitch` | Warning | Cross-validation between two independent sources; a mismatch does not affect constraints |
| `orphan_pitches_dropped` | Warning | Pitches without a matching plate appearance are dropped (required by the foreign key); the count is recorded |
| `range_violation_nulled` / `range_violation_rows_dropped` | Warning | Records how many out-of-range values the cleaning stage repaired |
| `unknown_pitch_type_mapped_to_UN` | Warning | Missing pitch types are acceptable; abnormal counts need attention |
| `chadwick_unmatched` | Warning | Rookies may not be registered yet; the player is kept and cross-source IDs are set to null |
| `failed_downloads`, `games_without_statcast` | Warning | A single-game failure does not abort the pipeline, but it must be visible in the summary |
| `null_rate:{col}` (velocity, spin rate, location, exit velocity, etc.) | Warning | Completeness metric; exceeding the threshold indicates a source anomaly |

---

## 3. Decision tree

```mermaid
flowchart TD
    S([Start processing an object]) --> C1{"Local raw cache exists<br/>and not FORCE_REFRESH?"}
    C1 -- Yes --> R1["Read cache<br/>do not re-register if raw.api_response already has a record with the same parameters"]
    C1 -- No --> Q1["Send request ≤5 req/s, timeout 30s"]
    Q1 --> C2{"Request succeeded?"}
    C2 -- "connection error / timeout / 429 / 5xx" --> RT["Exponential backoff retry ≤5 times"] --> C2b{"Succeeded after retry?"}
    C2b -- No --> FL["Record failed key<br/>skip this object, pipeline continues<br/>warning:failed_downloads"]
    C2 -- "4xx other than 429" --> FL
    C2b -- Yes --> W["Atomic write to data/raw/"]
    C2 -- Yes --> W
    W --> R1
    R1 --> G1{"Game codedGameState = F<br/>and gameType = R?"}
    G1 -- "No, e.g. Postponed=D" --> X1["Exclude, record reason"]
    G1 -- Yes --> G2{"Same game_pk already seen?<br/>postponed makeup / suspended resumption"}
    G2 -- Yes --> X2["Keep the latest Final record"]
    G2 -- No --> P1
    X2 --> P1{"Player matched in Chadwick<br/>by MLBAM?"}
    P1 -- No --> P2["Set cross-source IDs to NULL, log it<br/>player kept"]
    P1 -- Yes --> P3{"An ID maps to multiple players?"}
    P3 -- Yes --> P4["Set that ID to NULL to satisfy UNIQUE"]
    P3 -- No --> T1
    P2 --> T1
    P4 --> T1{"Pitch-type code in dim_pitch_type?"}
    T1 -- Yes --> V1
    T1 -- "No, and it is automatic_ball / automatic_strike" --> T2["Map to AB / AS"] --> V1
    T1 -- "No / missing" --> T3["Map to UN"] --> V1
    V1{"Value out of range?"}
    V1 -- "nullable columns such as release_speed" --> V2["Set the value to NULL, keep the row"]
    V1 -- "non-null columns balls / strikes" --> V3["Drop the row"]
    V1 -- No --> D1
    V2 --> D1
    V3 --> D1{"Quality check failed?"}
    D1 -- "Blocking" --> D2["pipeline_run=failed<br/>do not load"]
    D1 -- "Warning" --> D3["Write to data_quality_result, continue"]
    D1 -- No --> U1
    D3 --> U1{"Upsert primary-key conflict?"}
    U1 -- "No" --> U2["INSERT"]
    U1 -- "Yes, and row content differs" --> U3["DO UPDATE"]
    U1 -- "Yes, and content is identical" --> U4["Skip, not counted in rows_loaded"]
    U2 --> E{"Any SQL error inside the transaction?"}
    U3 --> E
    U4 --> E
    E -- Yes --> E1["Full ROLLBACK<br/>pipeline_run=failed + error_message"]
    E -- No --> E2["COMMIT → REFRESH mart → success"]
```

---

## 4. Design decision log

| # | Decision point | Options | Final choice | Rationale |
|---|---|---|---|---|
| 1 | How to pull Statcast | ① `pybaseball.statcast()` for the whole league, then filter by `game_pk`; ② `statcast(team='BOS')`; ③ call Savant `statcast_search/csv` directly, querying once with `team=BOS` and once with `opponent=BOS` | ③, split by week, with the server restricted to the regular season | Exploration showed that ② hard-codes `player_type=pitcher` in the request, so it **returns only pitches thrown by Red Sox pitchers — half the data is missing**. ③ gets all pitches from both sides with 2 requests per week, at about 1/15 of the data volume of ①. A `game_pk` filter is still applied as a safety net |
| 2 | Plate-appearance index alignment | Use the Statcast index; use the feed index | `at_bat_index = feed.atBatIndex` (0-based); mapped from `Statcast.at_bat_number − 1` | Checked one by one across 532 plate appearances in 7 games: batters match 100%. The plate-appearance table comes from the feed, so using the feed as the reference naturally satisfies the pitch → plate appearance foreign key. A blocking check `at_bat_alignment_batter_matches_pa` was added to prevent regressions |
| 3 | `outs_before` | Use Statcast `outs_when_up`; derive from the feed | Feed: `count.outs` of the previous plate appearance in the same half-inning; 0 for the first plate appearance of a half-inning | The plate-appearance table must cover plate appearances with no pitches (e.g. automatic intentional walks); 532/532 match Statcast |
| 4 | `runners_before` encoding | Bitmask integer; '1_3' string; NULL for empty bases | Occupied base numbers in ascending order joined by `_` (`'1'`, `'1_3'`, `'1_2_3'`), **empty bases are `'0'`**, NULL only means unknown | Consistent with the `'1_3'` example in the schema comment and readable; distinguishes empty bases from unknown |
| 5 | `runners_before` source | Statcast first-pitch `on_1b/2b/3b`; derive from the feed | Feed: `matchup.postOnFirst/Second/Third` of the previous plate appearance in the same half-inning; empty at the start of a half-inning; **in the regular season since 2020, extra-inning half-innings start with `'2'`** (automatic runner) | The feed has no pre-plate-appearance base-state field. The extra-inning automatic runner does not appear in the previous plate appearance's post state, so it needs a separate rule. Cross-validated against the Statcast first pitch: 532/532 in a one-week sample and 140/140 in an extra-inning game plus a suspended-and-resumed game; kept as a warning check |
| 6 | Automatic balls / automatic strikes | Drop; keep as `UN`; encode separately | Keep: `automatic_ball` → `'AB'`, `automatic_strike` → `'AS'` | Automatic balls (pitcher pitch-clock violations or intentional walks) and automatic strikes (batter pitch-clock violations) each occupy a `pitch_number` in Statcast and affect the count; dropping them would leave gaps in the numbering. They are not counted in `pitch_count` (pitches actually thrown in the plate appearance). `AS` was only discovered during the full-season run (8 pitches); it did not occur in the one-week sample |
| 7 | Unknown / missing pitch types | Set to NULL; map to a placeholder code | Map to `'UN'`; `dim_pitch_type` is preloaded with the complete Savant pitch-type catalogue (21 codes, including `UN`/`AB`/`AS`/`PO`/`IN`/`FA`) | The foreign key is always satisfied; grouping the mart by `pitch_type_code` never produces a NULL group |
| 8 | Out-of-range data | Drop the whole row; set to NULL; clip to the bound | Nullable columns (e.g. `release_speed`) are set to NULL and the row kept; non-null columns (`balls`/`strikes`) drop the row; everything is counted in DQ | Dropping rows would break the per-game pitch-count reconciliation and the count sequence; clipping would fabricate data |
| 9 | NUMERIC precision | Let the database round; round before loading | Round to `NUMERIC(p,s)` before loading; convert integer columns to `Int64`; precision overflow is treated as out of range and set to NULL | CSV and database values are identical, and an overflow does not fail the whole transaction |
| 10 | Game-status filter | `abstractGameState = Final`; `detailedState = Final`; `codedGameState = F` | `codedGameState == 'F'` and `gameType == 'R'`; keep the latest record per `game_pk`; window by `officialDate` | Postponed games also have `abstractGameState` = `Final`; `officialDate` matches Statcast's `game_date` (also for suspended-and-resumed games) |
| 11 | `pitcher_id` (plate appearance) | First pitcher; pitcher at the end | `matchup.pitcher` (the pitcher at the end of the plate appearance) | When the pitcher changes mid-plate-appearance the feed only gives the final pitcher; the per-pitch pitcher stays exact in `fact_pitch` |
| 12 | SCD2 implementation | Incrementally compare each run against current rows in the database; rebuild from all snapshots each time | Each run rebuilds the team's season history from **all locally cached roster snapshots for the season**, then syncs on the logical key `(player_id, team_id, valid_from)`: UPDATE changed rows, INSERT new rows, DELETE obsolete versions | The result is deterministic, regardless of how many runs the season is split into; unchanged rows keep their original `history_id`. The table has only a BIGSERIAL primary key and no unique constraint usable for `ON CONFLICT` |
| 13 | SCD2 version boundaries | — | The tracked dimensions are `(team, roster_status, jersey_number)`; `valid_to` = date of the first snapshot where the version no longer holds − 1 day; a version still holding in the latest snapshot has `valid_to = NULL, is_current = TRUE` | With daily snapshots the date precision is 1 day; leaving the roster and returning opens a new version |
| 14 | Idempotency strategy | Delete then insert; `ON CONFLICT DO UPDATE` | Staging temp table (COPY) + `INSERT … ON CONFLICT (pk) DO UPDATE … WHERE (…) IS DISTINCT FROM EXCLUDED` | Re-running the same window inserts 0 rows and updates 0 rows; `rows_loaded` faithfully reflects the amount of change; audit columns (`updated_at`, `loaded_run_id`) do not take part in change detection |
| 15 | Transaction boundaries | One transaction per table; one transaction overall | The 8 core tables in **one transaction**; `pipeline_run`, `data_quality_result` and `raw.*` each committed independently | Core either fully succeeds or stays unchanged; run records, quality results and raw data are kept even if core fails, which helps troubleshooting |
| 16 | `raw.api_response` dedup | Insert every time; check whether the parameters already exist | On a cache hit where the database already has the same `(source, endpoint, request_params)`, skip; on a forced refresh, insert a new version | The table has no unique key; this is idempotent while still keeping new versions after a forced refresh |
| 17 | Schema initialization | Edit `schema.sql` to add `IF NOT EXISTS`; catalogue check | Parse `schema.sql` into 20 objects and query `to_regclass`: none → run in a single transaction, all → skip, some → raise an error | `schema.sql` is not modified; unnamed `CREATE INDEX ON` statements create duplicate indexes when re-run, so the script cannot simply be executed multiple times |
| 18 | Cross-source IDs | Drop the player if unmatched | Keep the player, set the ID to NULL and log it; FanGraphs `-1` is treated as missing; IDs shared by multiple players are set to NULL | Satisfies the UNIQUE constraint without losing players referenced by fact tables |
| 19 | Player bio source | Use only `/people`; feed first, `/people` for gaps | Feed `gameData.players` first; players on the roster who did not play, or otherwise missing, are backfilled in bulk via `/people` (100 per batch) | The feed already carries complete bios (`batSide`, `pitchHand`, `birthDate`, `mlbDebutDate`), which greatly reduces requests |
| 20 | CSV–database consistency | — | Core tables: the CSV comes from the cleaned result before loading, and the check verifies that the number of database rows matching the CSV primary keys equals the CSV row count; `etl.*`, `raw.*`: exported as whole tables from the database after a successful run | The database may have accumulated several windows, so comparing by primary key is the accurate approach; the metadata tables are cumulative logs, so whole-table export guarantees consistency. `player_team_history.history_id` is a database-generated surrogate key and is omitted from the CSV |

---

## 5. Data exploration findings (where reality differed from expectations)

All of the following come from real responses. The exploration sample is 2025-05-19 to 2025-05-25 (7 games, including one doubleheader and two postponements), plus extra-inning game 778386 and suspended-and-resumed game 777294.

1. **`pybaseball.statcast(team=...)` returns only half the data**: its request template hard-codes `player_type=pitcher&team=BOS`, so the result contains only pitches thrown by Red Sox pitchers (only the top halves for home games). Game 777815 returned just 164 pitches, while the feed has 381. After adding the `opponent=BOS` query the total is 381, an exact match.
2. **Postponed games also have `abstractGameState` = `Final`**: the field that actually distinguishes them is `codedGameState` (`F` = Final, `D` = Postponed). The 2025 Red Sox schedule has 167 records, 4 of them Postponed, corresponding to 162 distinct Final `gamePk` values.
3. **The same `gamePk` can appear twice in the schedule**: ① a postponed game made up later (777809: first Postponed, then Final in a doubleheader); ② a suspended-and-resumed game (777294: started 07-01, finished 07-02, both records Final). **The `officialDate` of the postponed record has already been changed to the makeup date**.
4. **For a suspended-and-resumed game, Statcast `game_date` is the original date** (07-01), which matches the feed's `officialDate` but not the actual resumption date, so the window must be filtered on `officialDate`.
5. **Index origin**: feed `atBatIndex` is 0-based, Statcast `at_bat_number` is 1-based; `pitch_number` is 1-based on both sides and numbered within the plate appearance.
6. **The feed has no pre-plate-appearance base state**: `matchup` only has `postOnFirst/Second/Third`, so the state before a plate appearance can only be derived from the previous one.
7. **The extra-inning automatic runner** does not appear in the previous plate appearance's post state and must be added by rule; checked against the Statcast first pitch, 4/4 match.
8. **Automatic balls**: Statcast records them as `description='automatic_ball'` with an empty `pitch_type`, occupying a `pitch_number`; in the feed they are events with `type='no_pitch'` and `isPitch=false`, but they carry a `pitchNumber`. In the per-game reconciliation these events must be counted on the feed side to match Statcast exactly (6 across the 7 games).
9. **`playEvents[].count` is the count after the pitch**, whereas Statcast `balls/strikes` is the count before the pitch. Therefore the count in `fact_pitch` is taken from Statcast.
10. **The `groupby().first()` trap**: it takes the first **non-null value** of each column. When a stolen base happens mid-plate-appearance, it treats the post-steal runner state as the first-pitch state, so `nth(0)` must be used instead. The initial cross-validation falsely reported 20 mismatches because of this.
11. **`FA` (Other)** comes mainly from position players pitching (e.g. 54.8 mph), which is still within the CHECK range of 30–110; the same applies to `EP` (Eephus).
12. **Roster status**: the 40-man roster endpoint returns about 44 players (the 60-day injured list does not count against the 40-man limit); status codes include `A` / `RM` / `D10` / `D15` / `D60`, and some players have no `jerseyNumber`.
13. **Chadwick**: `key_fangraphs` is an int with `-1` meaning missing; `key_bbref` / `key_retro` are strings, empty when missing. All 100 players in the sample were matched.
14. **Venue roof type** can be taken directly from the feed's `gameData.venue.fieldInfo.roofType`, with no extra request to the venues endpoint.
15. **Savant CSV must be explicitly decoded as UTF-8**, otherwise accented names (e.g. José) become garbled.
16. **`automatic_strike`** (batter pitch-clock violation) did not occur in the one-week sample; there are 8 in the full season. They also have no `pitch_type`; they were initially mapped to `UN`, and the placeholder code `AS` was added later.
17. **Base-state timing differences**: across the full season, 14 plate appearances have a feed-derived `runners_before` that differs from the Statcast first pitch. Inspecting each one showed that a baserunning event occurred before the first pitch in every case (e.g. game 776247, plate appearance 51: the runner on first was picked off before the first pitch).
18. **Tracking outliers**: only 1 pitch in the full season has an out-of-range `release_speed` (21.7 mph, pitch type UN, Crochet); it was set to NULL per the rules.
19. **Chadwick unmatched**: only 1 player in the full season (Sam Benschoter, 680397). He appears only on the 40-man roster, has no MLB debut, and is not yet in Chadwick.

### 5.1 2025 full-season run results

| Metric | Value |
|---|---|
| Window | 2025-03-27 ~ 2025-09-28 |
| Final regular-season games | 162 (7 of them doubleheader games; 4 Postponed records and 1 duplicate record of a suspended-and-resumed game in the schedule were excluded) |
| Network requests / first download time | 388 requests, about 6.5 minutes for the whole notebook; about 1 minute to re-run when everything hits the cache |
| `data/raw/` size | About 158 MB |
| `core.fact_pitch` | 47,913 rows (187 of them `AB`/`AS` automatic balls/strikes, 0 `UN`) |
| `core.fact_plate_appearance` | 12,396 rows |
| `core.dim_player` | 956 players (including opponents; 6 backfilled via `/people`) |
| `core.player_team_history` | 245 rows (186 daily roster snapshots) |
| `core.dim_venue` / `dim_team` / `dim_pitch_type` | 23 / 30 / 21 |
| Per-game Statcast vs feed pitch counts | 162 / 162 games match exactly |
| Quality checks | 100 checks: all 84 blocking checks passed; 3 warning checks did not pass (base-state timing differences 14, out-of-range nulled 1, Chadwick unmatched 1); reasons above |
| Idempotency | Re-running the same window: `rows_loaded = 0`, row counts unchanged in every table, `raw.*` not re-registered |

Run records in `etl.pipeline_run`: run 1 is the one-week trial, run 2 is the first full-season load (58,939 rows), run 3 is the re-run after adding the `AS` code (1 row inserted, 8 rows updated), and run 4 is the idempotency re-run (0 rows).

---

## 6. How to run

### 6.1 Environment

```bash
# Option A (recommended): just open the notebook. When the first cell detects that the kernel is not 3.11,
# it automatically runs conda create -p .venv-py311 python=3.11 and registers the kernel redsox-py311.
# Switch to that kernel and re-run; dependencies are installed silently by the cell.

# Option B: manual
conda create -p .venv-py311 python=3.11 ipykernel -y
.venv-py311/python -m pip install -r requirements.txt
.venv-py311/python -m ipykernel install --user --name redsox-py311 --display-name "Python 3.11 (redsox)"
```

### 6.2 Database

```bash
cp .env.example .env      # fill in the password of the postgres user; .env is already in .gitignore
# Local PostgreSQL: no need to create the database manually; the notebook creates the redsox database and runs schema.sql
# Or with Docker:
POSTGRES_PASSWORD=... docker compose up -d
```

### 6.3 Execution

```bash
# One-week trial window
REDSOX_WINDOW_START=2025-05-19 REDSOX_WINDOW_END=2025-05-25 \
  .venv-py311/Scripts/jupyter nbconvert --to notebook --execute notebooks/01_collect_clean_load.ipynb --inplace

# Whole season (leave the window empty)
.venv-py311/Scripts/jupyter nbconvert --to notebook --execute notebooks/01_collect_clean_load.ipynb --inplace

# Other parameters: REDSOX_SEASON=2024  REDSOX_RUN_TYPE=incremental  REDSOX_FORCE_REFRESH=1
```

### 6.4 Tests

```bash
.venv-py311/python -m pytest -q                     # unit tests
# Database integration tests (they wipe the schemas in the target database; use a disposable database):
REDSOX_TEST_DATABASE_URL=postgresql+psycopg://postgres:...@localhost:5432/redsox_test \
  .venv-py311/python -m pytest -q
```

---

## 7. Known limitations and next steps

**Known limitations**

* **Roster history covers only the Red Sox**: opposing players exist only in `dim_player`, not in `player_team_history`; after a Red Sox player is traded away, his history with the new team is not recorded.
* **SCD2 precision is limited by the snapshot start**: when backfilling, the first version's `valid_from` is the date of the first snapshot ("first observed"), not the true join date; when snapshots have gaps, a change date can only be pinned down to between two adjacent snapshots. `is_current` means "still holds in the latest snapshot".
* SCD2 relies on locally cached roster snapshots for its rebuild; when switching machines, keep `data/raw/mlb/roster/`, or change it to read from `raw.api_response`.
* A plate appearance's `pitcher_id` is the pitcher at the end of the plate appearance, so plate appearances with a mid-at-bat pitching change are credited to the second pitcher.
* `mart.pitcher_arsenal_season` is defined by the schema and includes `AB` / `AS` (automatic ball/strike) groups. Downstream presentation should filter them out; the notebook's example query already does so.
* `runners_before` is defined as the base state **at the start of the plate appearance**. When a pickoff, stolen base or wild pitch happens after the plate appearance starts but before the first pitch, it differs from the Statcast first-pitch base state (2025 full season: 14 / 12,396, about 0.11%). This is a definitional difference, not an error, and is kept as a warning check.
* The Savant CSV is an unofficial endpoint and its fields may change; a single query has a cap of about 25,000 rows, and weekly single-team queries stay far below it.
* `raw.api_response` stores the full feed as JSONB per the schema, roughly a few hundred MB for a whole season.

**Next steps**

1. **ML module**: train models such as xBA / whiff probability on `fact_pitch`, write model versions to `ml.model_version` and per-pitch predictions to `ml.pitch_prediction` (foreign key to `fact_pitch`), serving as the data source for visualizing model output. **The first model is done**: whiff-probability logistic regression, see `docs/en/ml_logistic_regression.md`.
2. **Biomechanics module**: ingest OpenBiomechanics Project motion-capture data to populate `biomech.dim_athlete / session / trial / dim_signal / timeseries` (long format, time aligned to the release frame). Per the schema design, athletes are anonymous and not linked to `dim_player`.
3. Incremental-mode scheduling (daily `incremental` runs with cron or Airflow).
4. Expand to the whole league: partition `fact_pitch` by season (already suggested in the schema comments) and split Statcast by day.
5. Turn quality check results into a dashboard: track trends of warning metrics by `run_id`.
