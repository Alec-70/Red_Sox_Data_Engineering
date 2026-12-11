# Whiff Probability Model · Logistic Regression Factor Analysis and Prediction

> English companion of `docs/zh/ml_logistic_regression.md`. The Chinese file is the original; its decision log is authoritative.

> Notebook: `notebooks/02_logistic_regression_whiff.ipynb` · HTML reports: `reports/02_logistic_regression_whiff.html` (with code), `reports/02_logistic_regression_whiff_report.html` (business reading version) · Code: `src/redsox_pipeline/ml/`
>
> The notebook, both HTML reports and the code are in **English**; the Chinese explanation is `docs/zh/ml_logistic_regression.md`.
>
> For the upstream data pipeline see `docs/en/workflow.md`. This phase only reads `core.*` / `mart.*` and only writes `ml.model_version` and `ml.pitch_prediction`.

---

## 1. Business question and target definition

**Question**: What drives a pitcher's "whiff ability"? After controlling for location, count, matchup and batter quality, how much do velocity, movement, spin rate and release point each contribute? Which pitchers and which pitch types have an actual whiff rate above or below what their pitch quality would predict?

| Item | Definition |
|---|---|
| Prediction target | P(whiff \| swing), at the pitch level |
| Swing | `description` ∈ {`swinging_strike`, `swinging_strike_blocked`, `foul`, `foul_tip`, `hit_into_play`}; **bunts excluded** (`foul_bunt`, `missed_bunt`, `bunt_foul_tip`, 95 in total) |
| Whiff | `swinging_strike` + `swinging_strike_blocked`, consistent with the definition of `mart.pitcher_arsenal_season.whiff_rate_all_pitches`. A `foul_tip` makes contact and counts as a non-whiff |
| Sample scope | 2025 regular season, the 162 games involving the Red Sox; placeholder pitch types `AB`/`AS`/`UN` and the `other` family (EP/FA/KN, 60 pitches in total) are excluded |
| Sample size | 22,976 swings → 107 rows dropped for missing values → **22,809 rows**, whiff rate 23.7% |
| Business use | (1) Rank the drivers, for pitch design and pitch-mix discussions; (2) use the "actual − expected" whiff rate to evaluate residual performance after accounting for pitch quality; (3) what-if simulation |

---

## 2. Overall pipeline

```mermaid
flowchart TD
    A["Load data<br/>core.fact_pitch + dim_game + dim_player + dim_pitch_type<br/>(all 47,913 pitches)"] --> B["Feature engineering<br/>label · handedness normalisation · location · count<br/>primary-fastball baseline (prior pitches only)<br/>batter whiff tendency (earlier dates only + EB shrinkage)"]
    B --> C{"Leakage / split checks"}
    C -- fail --> X["Stop"]
    C -- pass --> D["Time-based split<br/>train 3/27–7/31 · validation Aug · test Sep"]
    D --> E["Baselines<br/>constant · pitch type only"]
    D --> F["Main-model tuning<br/>choose C by monthly expanding-window CV"]
    F --> G["Final model<br/>refit on train + validation<br/>sklearn L2 + statsmodels unregularised inference"]
    G --> H["Factor analysis<br/>OR / per-unit effects · AME · PDP · location heatmap<br/>WoE/IV · VIF"]
    G --> I["Validation<br/>discrimination · calibration · PSI · CV stability<br/>Box–Tidwell · DFBETAS · thresholds · mart consistency · GBM comparison"]
    E --> I
    H --> J{"All blocking checks passed?"}
    I --> J
    J -- no --> X
    J -- yes --> K["Persistence<br/>ml.model_version upsert<br/>ml.pitch_prediction sync<br/>models/*.joblib"]
    K --> L["HTML reports<br/>full version + --no-input business version"]
```

| Step | What it does | Output / writes |
|---|---|---|
| Load | `features.load_pitches`: every pitch of the season, sorted by `(game_date, game_pk, at_bat_index, pitch_number)` | DataFrame |
| Feature engineering | `features.build_model_frame`: label, arm-side normalisation, `plate_z_norm` / `plate_x_inside`, count (3-0 merged into 2-0), primary-fastball baseline and differences, batter whiff tendency | 22,809-row model sample + `FeatureReport` |
| Checks | Feature columns do not intersect `LEAKAGE_COLUMNS`; the three sets have no overlapping dates and no game spans two sets | Blocking checks |
| Baselines | `DummyClassifier(prior)`; logistic regression on one-hot `pitch_type_code` only | Validation / test metrics |
| Tuning | `model.tune_C`: C ∈ {0.003 … 10}, 3-fold monthly expanding window, selected by mean log loss | C = 0.1 |
| Final model | Fit on train + validation (19,323 rows); statsmodels `Logit` is fit on **the same design matrix** to obtain standard errors and confidence intervals | sklearn pipeline + inference results |
| Factor analysis | `factors.*`: coefficient table, per-unit OR, AME, PDP, location surface, WoE/IV, VIF | Tables + figures `reports/figures/06–09` |
| Validation | `validation.*`: see Section 6 | Check table |
| Persistence | `persist.upsert_model_version`, `persist.sync_predictions`, `persist.save_bundle` | 1 row in `ml.model_version`, 22,809 rows in `ml.pitch_prediction`, `models/whiff_logit_2025.1.0.joblib` |
| Reports | `nbconvert --to html` (two reports) | `reports/*.html` |

### 2.1 Model structure

```
logit P(whiff) = β0
  + Σ_family β_family                                   (family dummies, reference = fastball family)
  + Σ_family Σ_k β_{family,k} · z_{family,k}            (within-family standardised physical features, nested interactions)
  + Σ_k γ_k · (standardised z_{fastball,k}²)            (quadratic terms for fastball velocity / IVB / extension)
  + cubic polynomial(clip(plate_z_norm), clip(plate_x_inside)) (including the height × horizontal cross terms)
  + Σ_count δ_count + θ · same_side + λ · batter_whiff_logit
```

* Physical features for the fastball family: velocity, IVB, arm-side horizontal movement, spin rate, extension, release height, horizontal release position (arm side).
* Breaking-ball and offspeed families: **velocity difference / IVB difference / horizontal movement difference** relative to the primary fastball, spin rate, extension, release height, horizontal release position.
* With within-family z-score nesting, a coefficient directly represents "the effect of +1 SD within that family", and a family dummy represents that family's difference at an average pitch; dividing a coefficient by the within-family SD converts it to an effect per physical unit.

---

## 3. Decision tree

```mermaid
flowchart TD
    S([One pitch row]) --> A{"description is a swing<br/>and not a bunt?"}
    A -- no --> A0["Not in the model sample<br/>(still used to compute the primary-fastball baseline)"]
    A -- yes --> B{"pitch_type_code ∈ AB/AS/UN<br/>or family = other?"}
    B -- yes --> A0
    B -- no --> C{"Is the candidate feature only known after the pitch?<br/>launch_* / bb_type / description / zone ..."}
    C -- yes --> C0["Listed in LEAKAGE_COLUMNS<br/>blocked by assert_no_leakage"]
    C -- no --> D{"Do history-based features use only past data?"}
    D -- "no" --> C0
    D -- "yes: fastball baseline = earlier pitches<br/>batter tendency = earlier dates" --> E{"Required fields missing?"}
    E -- "yes (0.47%)" --> E0["Drop the row"]
    E -- no --> F{"Pitcher has not thrown an FF/SI before?"}
    F -- yes --> F0["Impute with the training-period league mean and flag<br/>(1.4%, warning threshold 5%)"]
    F -- no --> G
    F0 --> G{"VIF?"}
    G -- "≥ 10" --> G0["Block: merge / drop / convert to difference"]
    G -- "5–10" --> G1["Warning"]
    G -- "< 5 (max 2.36)" --> H{"Box–Tidwell p < 0.01?"}
    G1 --> H
    H -- "yes" --> H0["Add within-family quadratic terms<br/>(fastball velocity / IVB / extension)"]
    H -- no --> I
    H0 --> I{"Both sklearn and statsmodels converge<br/>and no perfect separation?"}
    I -- no --> I0["Blocked by ModelFitError"]
    I -- yes --> J{"Test AUC and log loss<br/>both beat both baselines?"}
    J -- no --> I0
    J -- yes --> K{"Calibration slope ∈ [0.8, 1.2]<br/>and |intercept| ≤ 0.2?"}
    K -- no --> I0
    K -- yes --> L{"PSI ≥ 0.25?"}
    L -- yes --> L0["Warning: significant drift, record feature name"]
    L -- no --> M
    L0 --> M{"Level of failed checks?"}
    M -- "blocking" --> I0
    M -- "warning / all passed" --> N{"Write to ml.*"}
    N -- "(model_name, version) already exists" --> N1["DO UPDATE, keep model_version_id"]
    N -- "prediction key exists with same value" --> N2["Skip (predicted_at unchanged)"]
    N -- "prediction value changed" --> N3["UPDATE + refresh predicted_at"]
    N -- "in database but not in this run" --> N4["DELETE stale predictions"]
```

---

## 4. Design decision log

| # | Decision point | Options | Final choice | Rationale |
|---|---|---|---|---|
| 1 | Prediction target | Plate-appearance outcome; whether a batted ball is a hit; pitch-level whiff | Pitch-level P(whiff \| swing) | Maps directly onto the `ml.pitch_prediction` table reserved in the schema (pitch-level foreign key); the definition can be aligned with the mart, enabling actual vs. expected comparisons |
| 2 | `foul_tip` | Count as whiff; count as non-whiff | Non-whiff | The batter made contact; consistent with the mart's `whiff_rate_all_pitches` definition (counting it as a whiff would change the whiff rate from 23.5% to 25.5%) |
| 3 | Bunts, `other` family | Keep; exclude | Exclude | Bunts are not normal swings; EP/FA/KN have only 60 pitches and behave unusually (mostly position players pitching) |
| 4 | Model form | Single model; three per-family sub-models | **Single model + family × physical feature nested interactions** | User's choice. Only one model version to maintain; after nested standardisation, coefficient interpretation is equivalent to sub-models |
| 5 | Time split | Random; grouped by game; by time | Train 3/27–7/31, validation August, test September | Mimics deployment and avoids leakage from the same game or from the future; March has only 5 games and is merged into training |
| 6 | Regularisation | None; L1; L2; elastic net | L2, C selected by monthly expanding-window CV (0.1) | L2 coefficients are stable with collinear features; log loss differences across C are small (0.4464–0.4530), the minimum was chosen |
| 7 | Inference | sklearn coefficients; bootstrap; statsmodels | Unregularised statsmodels `Logit` on the same design matrix | Provides standard errors, p-values and confidence intervals; at C = 0.1 it is nearly identical to the sklearn coefficients |
| 8 | Location encoding | Raw linear; B-splines; polynomial | Clip to the training-set 0.5%–99.5% quantiles, standardise, then a **cubic polynomial** (including cross terms) | B-splines have condition numbers of 384–421 and very large SEs on the boundary basis functions; the cubic polynomial has a condition number of 46 and the best AIC (14035 vs 14066), with the same validation log loss as splines (0.4302) |
| 9 | Non-linearity in physical features | All linear; splines; quadratic terms | Within-family centred quadratic terms for fastball velocity, IVB and extension | All three have Box–Tidwell p < 0.01; adding them moves validation log loss 0.4304 → 0.4281 and AUC 0.7716 → 0.7761; centring uses training-set statistics and is done inside the pipeline |
| 10 | Reference for comparing pitch types | Absolute physical values; differences from the primary fastball | Differences from the primary fastball for breaking balls / offspeed; absolute values for fastballs | Industry "velocity gap / movement gap" logic; also reduces collinearity between velocity and movement (max VIF 2.36) |
| 11 | Primary-fastball baseline | Season mean; same-game mean; cumulative mean of prior pitches | Cumulative mean of the FF/SI the pitcher threw **before this pitch**; if there is no history, impute with the training-period league mean and flag | Uses no future information; 1.4% of rows need imputation |
| 12 | Batter control variable | No control; batter fixed effects; historical whiff rate | Whiff rate from **earlier dates**, with empirical Bayes shrinkage using Beta(μ, κ), μ = 0.238, κ = 52 pseudo-swings (method of moments) | Confirmed by the user. Fixed effects would overfit and cannot handle new batters; same-day data is excluded because the schema has no game start time, so doubleheaders cannot be ordered |
| 13 | Switch hitters | Drop; infer as opposite side to the pitcher | Assume they stand on the side opposite the pitcher (8.8% of swings) | True in the vast majority of cases; the schema has no batting side for each plate appearance |
| 14 | Sparse counts | Keep all 12 states; merge | 3-0 (31 swings) merged into 2-0 as `2-0/3-0` | The 3-0 coefficient had an SE of 0.54; in the influence sensitivity analysis this term shifted by 43 SEs |
| 15 | Missing values | Impute; drop | Drop (107 rows, 0.47%) | The missing rate is very low; the gain from imputation is not worth the added complexity |
| 16 | Influence threshold | Coefficient shift after removing the top 1% by Cook's D; DFBETAS | Threshold max \|DFBETAS\| < 1; removing the top 1% is kept only as an informational sensitivity analysis | **This was adjusted after seeing the first results**: removing the top 1% specifically deletes the points least consistent with the fit, so coefficients inevitably move in one direction (shift of 4.07 SE). DFBETAS is the standard per-observation influence measure (max 0.28) |
| 17 | Calibration threshold | Hosmer–Lemeshow; slope / intercept | Slope ∈ [0.8, 1.2] and \|intercept\| ≤ 0.2 are blocking; HL is a warning | With large samples HL rejects the null hypothesis very easily, so it is not suitable as a blocking condition |
| 18 | Threshold | 0.5; Youden J; fixed precision | Two scenarios: Youden J (0.190) and precision ≥ 45% (0.233) | Whiffs are the minority class (23.6%); a 0.5 threshold has no business meaning |
| 19 | Idempotent persistence | Insert a new version every time; upsert | Upsert on `(model_name, version)`; predictions synced by primary key, unchanged rows left untouched | Re-running the same version: `ml.*` row counts stay the same and `predicted_at` is not refreshed |
| 20 | Display layer | Streamlit app; notebook + HTML reports | Notebook + HTML reports only; the Streamlit app was removed | Deliverables are concentrated in the notebook and the two HTML reports, so there is no second display codebase or bilingual figure switch to maintain; the joblib bundle only stores the model and factor / validation results for reuse and reproducibility |

---

## 5. Factor analysis findings

Full numbers are in Section 5 of the notebook and in the corresponding HTML reports.

| Rank | Driver | Effect (final model before testing; AME in probability percentage points) |
|---|---|---|
| 1 | **Location height** (`plate_z_norm` quadratic term, standardised coefficient 0.87) | U-shaped: about 12% whiffs in the middle of the zone; rising quickly to 30%–55% above the top and below the bottom of the zone |
| 2 | **Two strikes** (0-2 / 1-2 / 2-2 / 3-2) | Odds 0.44–0.53× those at 0-0: batters protect by making contact. In the raw data 0-2 actually has a higher whiff rate, because pitchers throw outside the zone |
| 3 | **Horizontal location** (quadratic term) | The further from the centre, the more whiffs, with an interaction with height |
| 4 | **Pitch family** | At an average pitch, the breaking-ball family has odds ×1.28 and the offspeed family ×1.33 (relative to the fastball family) |
| 5 | **Fastball velocity** | +1 mph → +0.96 pp (odds +6.6%), accelerating above 92 mph |
| 6 | **Fastball spin rate** | +100 rpm → +0.96 pp (odds +7.7%) |
| 7 | **Breaking-ball / offspeed velocity gap to the fastball** | Each additional 1 mph → +0.64 / +0.71 pp (odds +4.4% / +4.3%) |
| 8 | **Fastball IVB** | +1 in → +0.40 pp (odds +2.6%), accelerating above about 10 in |
| 9 | **Breaking-ball IVB gap to the fastball** | Less drop means more whiffs (odds +3.2% per inch). This partly reflects the within-family mix of sweeping sliders vs. curveballs |
| 10 | **Fastball arm-side movement** | +1 in → −0.24 pp (odds −1.9%): running / sinking fastballs are less likely to be whiffed |
| — | **Batter whiff tendency** (control variable) | +1 SD → odds ×1.20 |
| — | **Same-side matchup** | Odds ×1.13 |
| — | Release height, extension (breaking ball / offspeed) | Large point estimates (odds +24% to +28% per ft), but wide confidence intervals; secondary factors |

Univariate IV shows that location height is "strong" in all three families (0.43–0.94) and horizontal location is "strong" for breaking balls (0.39); all other physical features have univariate IV below 0.06. In other words, **pitch physics alone has very weak predictive power, which only emerges after controlling for location and count**, and this is why a multivariable model is needed.

---

## 6. Validation results

Test set = September 2025, 3,486 swings, never seen by the model during training or tuning.

### 6.1 Metrics

| Model | AUC | PR-AUC | Log loss | Brier | KS |
|---|---|---|---|---|---|
| **Main model (logit)** | **0.775** (95% CI 0.756–0.794) | 0.573 | **0.448** | 0.143 | 0.417 |
| GBM comparison | 0.777 | 0.587 | 0.444 | 0.141 | 0.407 |
| Pitch-type-only baseline | 0.603 | 0.290 | 0.534 | 0.176 | 0.172 |
| Constant baseline | 0.500 | 0.236 | 0.547 | 0.180 | 0.000 |

* The main model's AUC is 0.172 higher than the pitch-type baseline (paired bootstrap 95% CI 0.149–0.195).
* GBM is only 0.002 higher: interpretability comes at almost no cost.
* Validation set (August, using the model fit on the training set only): AUC 0.776, log loss 0.428. Consistent with the test set, with no sign of overfitting.

### 6.2 Check list

| Check | Level | Result | Rationale |
|---|---|---|---|
| Features contain no leakage columns | Blocking | Pass | Leakage would invalidate all conclusions |
| Time-split integrity (no overlapping dates, no game spans two sets) | Blocking | Pass | Same as above |
| Primary-fastball baseline imputation share ≤ 5% | Warning | 1.4%, pass | Too much imputation would dilute the "difference" features |
| sklearn convergence | Blocking | 28 iterations, pass | Coefficients from a non-converged fit are not trustworthy |
| statsmodels convergence and no perfect separation | Blocking | Pass, condition number 15.3 | Prerequisite for inference (SEs, p-values) |
| VIF < 10 | Blocking | Max 2.36, pass | Severe collinearity makes coefficient signs uninterpretable |
| VIF < 5 | Warning | Pass | — |
| Test AUC and log loss both beat the constant baseline | Blocking | Pass | Minimum requirement for the model to exist |
| Test AUC and log loss both beat the pitch-type baseline | Blocking | Pass | Shows that pitch physics, location and context features add value |
| Confidence interval of the AUC gain excludes 0 | Warning | [0.149, 0.195], pass | The gain is statistically significant |
| AUC gap to GBM ≤ 0.02 | Warning | 0.002, pass | Measures the cost of interpretability |
| Calibration slope ∈ [0.8, 1.2] | Blocking | 0.991, pass | Probabilities must be calibrated for business use |
| \|Calibration intercept\| ≤ 0.2 | Blocking | 0.015, pass | Same as above |
| Hosmer–Lemeshow p ≥ 0.05 | Warning | 0.607, pass | Too sensitive with large samples, so only a warning |
| All PSI < 0.25 | Warning | Max 0.108 (batter tendency), pass | Drift would affect post-deployment performance |
| No sign flips in the top 14 coefficients across CV | Warning | Pass | Coefficient signs must be stable to be interpreted |
| Box–Tidwell: no unaddressed non-linearity | Warning | Pass (quadratic terms added for 3 features) | Logit linearity assumption |
| max \|DFBETAS\| < 1 | Warning | 0.276, pass | No single observation dominates the conclusions |
| Consistency with mart r ≥ 0.6 | Warning | 0.886, pass | Consistency with business definitions |
| Predictions cover all in-scope swings | Blocking | 22,809 = 22,809, pass | Downstream needs full coverage |
| Prediction sync is idempotent | Blocking | Repeat sync makes 0 changes, pass | Re-runs must not produce duplicate data |

### 6.3 Other findings

* **PSI**: batter whiff tendency has a PSI of 0.108, mild drift, and this is by design: later in the season batters have more historical swings, so shrinkage is weaker and the distribution wider. The PSI of the model score itself is only 0.005.
* **Influence sensitivity** (informational): after removing the top 1% by Cook's D (193 rows), `plate_z_norm²` shifts by 4.07 SE. The removed points are mainly "whiffs far outside the zone"; deleting them flattens the U shape. This is an artefact of the method and does not indicate model instability.
* **Thresholds**: Youden J threshold 0.190, TPR 0.74, FPR 0.32; at precision ≥ 45% the threshold is 0.233, recall 0.63, flagging 33% of swings.
* **September residuals** (≥ 40 swings): Matz −13.1 pp, Houser −10.1 pp; Connelly Early +7.2 pp, J.T. Ginn +8.4 pp. Small samples; treat only as leads.

---

## 7. Model card

| Item | Content |
|---|---|
| Name / version | `whiff_logit` v2025.1.0 (`ml.model_version.model_version_id = 1`) |
| Intended use | Explain the drivers of whiffs; evaluate residual performance of pitchers and pitch types after accounting for pitch quality; what-if discussions |
| **Not suitable for** | Real-time single-pitch decisions (AUC 0.775, not a deterministic prediction); league-wide rankings (sample comes only from games involving the Red Sox); postseason (rule differences such as no automatic runner, and a different sample); evaluating batters (batters are only a control variable) |
| Training data | 2025-03-27 to 2025-08-31, 19,323 swings; test 2025-09-01 to 09-28, 3,486 swings |
| Known biases | (1) The Red Sox are involved in every pitch: Red Sox pitchers make up about half, other pitchers appear only against the Red Sox, and the opposing-batter sample is unbalanced; (2) single season, no cross-year validation; (3) pitch types are only distinguished at the family level, so within-family mix differences (slider, sweeper, curveball) leak into the physical coefficients; (4) batter tendency uses data from earlier dates, so early-season batters rely mostly on the prior; (5) switch hitters' batting side is inferred |
| Fairness / risk | No sensitive personal information involved; when conclusions are used for player evaluation, they must be combined with sample size and other evidence |
| Maintenance | For a new season, run notebook 02 and bump the version number; monitor feature and score PSI; retrain when the calibration slope falls outside [0.8, 1.2] |

---

## 8. How to run

```bash
# Prerequisite: phase 1 has already loaded the 2025 season into PostgreSQL (see docs/en/workflow.md) and .env is configured

# 1. Execute the notebook (about 4 minutes): train, validate, write ml.*, save models/*.joblib, generate reports/figures/
.venv-py311/Scripts/jupyter nbconvert --to notebook --execute notebooks/02_logistic_regression_whiff.ipynb --inplace

# 2. Generate the HTML reports
.venv-py311/Scripts/jupyter nbconvert --to html notebooks/02_logistic_regression_whiff.ipynb --output-dir reports --output 02_logistic_regression_whiff
.venv-py311/Scripts/jupyter nbconvert --to html --no-input notebooks/02_logistic_regression_whiff.ipynb --output-dir reports --output 02_logistic_regression_whiff_report

# 3. Tests
.venv-py311/python -m pytest -q                       # unit tests
REDSOX_TEST_DATABASE_URL=postgresql+psycopg://postgres:...@localhost:5432/redsox_test \
  .venv-py311/python -m pytest -q tests/test_db_integration.py   # wipes the target database; use a disposable database
```

Parameters (model version, split points, C grid, thresholds) are collected in the notebook's "0. Parameters" cell.

---

## 9. Known limitations and next steps

**Limitations**
* The sample covers only one season and games involving the Red Sox; there is no external cross-season or cross-team validation.
* Pitch types are used only at the family level; using `pitch_type_code` as a within-family fixed effect would be finer-grained but would weaken the interpretation of the physical-feature coefficients.
* Game context such as base state, score and inning is not included, nor are the previous pitch's type / location (sequencing effects).
* The batter control variable is updated by date, so early in the season it relies mainly on the prior.
* `ml.pitch_prediction` covers pitches from the training period, and those are in-sample predictions; when evaluating model performance, look only at the test set (September).

**Next steps**
1. Sequencing features: previous pitch type, location and velocity gap (tunnelling), a natural extension of decision 10.
2. Hierarchical model: pitcher and batter random effects (GLMM) to replace the empirical Bayes control variable and directly estimate pitchers' "whiff ability".
3. Cross-season validation: re-run phase 1 with 2024 data to test coefficient stability.
4. Integration with the biomechanics module: use release point, extension and similar features to connect with the motion-capture metrics in `biomech.*`.
5. Monitoring: write PSI and calibration metrics on every run and track their trends.
