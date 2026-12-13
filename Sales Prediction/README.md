# Sales Prediction Using Python — CodeAlpha Task 4

An end-to-end, production-structured Data Science & Machine Learning project built for **CodeAlpha Data Science Task 4 (Sales Prediction using Python)**. It forecasts product sales from advertising spend across **TV**, **Radio**, and **Newspaper**, models cross-channel synergy and diminishing returns, benchmarks 11 regression pipelines with strict leakage prevention, and delivers actionable marketing strategy insights alongside an interactive Flask web application and REST API.

---

## Project Structure

```text
├── app/
│   └── app.py                                  # Interactive Flask web UI + REST API (/api/predict, /api/optimize)
├── data/
│   ├── raw/advertising.csv                     # Raw 200-row Advertising dataset
│   └── processed/advertising_clean.csv           # Cleaned & analysis-enriched dataset
├── models/
│   ├── best_sales_model.joblib                 # Serialized winning scikit-learn pipeline
│   └── model_metadata.json                     # Full model benchmark leaderboard & parameters
├── notebooks/
│   └── sales_prediction_eda_and_modeling.ipynb # Story-driven EDA, modeling & diagnostics notebook
├── reports/
│   ├── figures/                                # 7 high-resolution EDA, benchmark & diagnostic plots
│   ├── marketing_insights.md                   # Actionable business & budget strategy report
│   └── metrics_summary.json                    # Full audit, bootstrap CIs, slices & sensitivity JSON
├── src/
│   ├── config.py                               # Centralized paths, constants & CV configuration
│   ├── data_prep.py                            # Data loading, schema validation, cleaning & enrichment
│   ├── eda.py                                  # Descriptive stats, OLS significance tests & EDA charts
│   ├── evaluate.py                             # Bootstrap CIs, slice analysis, sensitivity & insights report
│   ├── features.py                             # Stateless scikit-learn AdvertisingFeatureEngineer
│   ├── predict.py                              # Single/batch inference & SLSQP budget optimizer
│   └── train.py                                # 11-model benchmark, GridSearchCV & Repeated 5x5 CV selection
├── tests/
│   └── test_pipeline.py                        # Automated pytest suite for data, model, optimizer & API
├── main.py                                     # Single-command end-to-end pipeline orchestrator
├── pyproject.toml                              # Project metadata & pytest configuration
└── requirements.txt                            # Pinned Python environment dependencies
```

---

## Key Results & Model Benchmark

All models are evaluated on an identical stratified 80/20 train/test split (`160` train, `40` holdout test) with all feature engineering and scaling performed strictly inside `scikit-learn` `Pipeline` objects. Model selection uses **Repeated 5×5 Cross-Validation RMSE** on the training split only.

| Model | Repeated 5×5 CV RMSE | Holdout Test RMSE | Holdout Test MAE | Holdout Test R² |
|---|---:|---:|---:|---:|
| **Domain_ElasticNet (Selected)** | **0.3215 (± 0.0434)** | **0.3280** | **0.2645** | **0.99553** |
| Domain_Ridge | 0.3246 (± 0.0425) | 0.3265 | 0.2614 | 0.99557 |
| Domain_Huber | 0.3290 (± 0.0484) | 0.3160 | 0.2516 | 0.99585 |
| Stacking_Ensemble | 0.3350 (± 0.0485) | 0.3287 | 0.2631 | 0.99551 |
| SVR_RBF | 0.3784 (± 0.0759) | 0.3506 | 0.2823 | 0.99489 |
| ExtraTrees | 0.4516 (± 0.1259) | 0.4273 | 0.3427 | 0.99241 |
| RandomForest | 0.5323 (± 0.1286) | 0.5203 | 0.4010 | 0.98875 |
| GradientBoosting | 0.5439 (± 0.1072) | 0.5289 | 0.3918 | 0.98837 |
| Polynomial_Ridge (deg=3) | 0.6069 (± 0.2013) | 0.4525 | 0.3630 | 0.99149 |
| OLS_Linear_Baseline | 1.7288 (± 0.2830) | 1.6434 | 1.3306 | 0.88776 |
| Dummy_Mean_Baseline | 5.2812 (± 0.3977) | 4.9174 | 4.0002 | -0.00491 |

- **95% Bootstrap CIs (Holdout Test)**: R² ∈ `[0.9915, 0.9974]`, RMSE ∈ `[0.2562, 0.3999]`, MAE ∈ `[0.2100, 0.3275]`.
- **Generalization**: Train R² (`0.99669`), CV R² (`0.99613`), and Test R² (`0.99553`) align tightly with zero overfitting.

---

## Actionable Marketing Insights

1. **TV × Radio Synergy Drives Maximum Lift**: Pairing TV with Radio creates a strong positive multiplicative interaction (`TV × Radio`); high TV spend without Radio underperforms balanced allocations.
2. **Newspaper Is Statistically Redundant**: In multiple OLS regression, Newspaper is statistically insignificant (`p = 0.8599`) once TV and Radio are accounted for, and yields `0.0000` permutation importance in the selected model.
3. **Diminishing Returns on TV**: TV displays concave saturation at higher spend levels (`sqrt_TV`, `log1p_TV`); reallocating Newspaper budget and excess saturated TV spend into Radio boosts ROI.
4. **Optimized Median Budget Mix** (`$207.35k` total): Allocating `TV = $157.75k`, `Radio = $49.60k`, `Newspaper = $0.00k` increases forecasted sales from `14.569k` to `20.569k` units (`+6.000k` units at the same total spend).

---

## How to Run

### 1. Activate Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```powershell
.venv\Scripts\python.exe main.py
```

### 3. Run Automated Tests
```powershell
.venv\Scripts\pytest.exe -v
```

### 4. Launch the Interactive Web Dashboard & API
```powershell
.venv\Scripts\python.exe app/app.py
```
Then open `http://127.0.0.1:5000` in your browser, or query the REST API:
- `GET /api/health`
- `POST /api/predict` with `{"TV": 230.1, "Radio": 37.8, "Newspaper": 69.2}`
- `POST /api/optimize` with `{"total_budget": 200.0}`
