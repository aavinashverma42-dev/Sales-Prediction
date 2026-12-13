# Sales Prediction & Marketing Strategy Insights Report

## 1. Executive Summary
- **Selected Model**: `Domain_ElasticNet` (chosen strictly by lowest Repeated 5×5 CV RMSE on the training split).
- **Holdout Test Performance**: **R² = 0.9955** (95% Bootstrap CI: [0.9915, 0.9974]), **RMSE = 0.3280k units** (CI: [0.2562, 0.3999]), **MAE = 0.2645k units** (MAPE: 2.12%).
- **Generalization Check**: Train R² = `0.9967` vs Repeated CV R² = `0.9961` vs Test R² = `0.9955` — confirming high accuracy without overfitting.

## 2. Data Quality & Exploratory Findings
- **Dataset Size**: 200 raw records -> 200 clean records (0 missing targets, 0 duplicates removed, 0 invalid rows removed).
- **OLS Linear Baseline R²**: `0.8972` vs `Domain_ElasticNet` Test R² = `0.9955` — modeling TV-Radio synergy and TV diminishing returns captures substantial non-linear variance.
- **Statistical Significance (OLS t-test p-values)**:
  - **TV**: coef = `0.04576`, t = `32.809`, p = `1.51e-81` (highly significant)
  - **Radio**: coef = `0.18853`, t = `21.893`, p = `1.51e-54` (highly significant)
  - **Newspaper**: coef = `-0.00104`, t = `-0.177`, p = `0.8599` (statistically insignificant once TV & Radio are accounted for)

## 3. Channel Impact & Feature Importance
Permutation importance on the holdout test set (RMSE increase when channel values are shuffled):
- **TV**: +4.5963 RMSE (± 0.5476)
- **Radio**: +4.2758 RMSE (± 0.4758)
- **Newspaper**: +0.0000 RMSE (± 0.0000)

Marginal sales lift per additional \$1k spend (at median spend baseline: TV=$149.75k, Radio=$22.9k, Newspaper=$25.75k):
- **Radio**: **+0.2020k** units per \$1k spend
- **TV**: **+0.0364k** units per \$1k spend
- **Newspaper**: **+0.0000k** units per \$1k spend

## 4. Slice-Based Error Analysis (Holdout Test Set)
- **Low Spend Tier** (n=14): RMSE = `0.3443`, MAE = `0.2802`, Mean Bias = `0.0567`
- **Medium Spend Tier** (n=13): RMSE = `0.3856`, MAE = `0.3089`, Mean Bias = `0.0916`
- **High Spend Tier** (n=13): RMSE = `0.2339`, MAE = `0.2032`, Mean Bias = `-0.0303`

## 5. Actionable Marketing Recommendations
1. **Prioritize Joint TV + Radio Campaigns (Cross-Channel Synergy)**: High TV spend paired with near-zero Radio underperforms balanced TV+Radio campaigns due to strong multiplicative interaction (`TV × Radio`).
2. **Reallocate Newspaper Spend Toward Radio & TV**: Newspaper exhibits negligible marginal lift and lacks statistical significance (p > 0.05) when controlling for TV and Radio.
3. **Respect Diminishing Returns on TV**: TV displays concave saturation above ~\$180k–\$220k; once TV reaches saturation, incremental budget yields much higher ROI when shifted to Radio.
4. **Model-Optimized Median Budget Mix** (Total Budget = \$207.35k):
   - Recommended Allocation: **TV = \$157.75k**, **Radio = \$49.6k**, **Newspaper = \$0.0k**
   - Projected Sales: **20.569k units** (vs median baseline **14.569k units**, lift of **+6.0k units** at identical total spend).
