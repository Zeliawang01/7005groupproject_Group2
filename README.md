# 7005 Group Project: College Earnings Analysis

This repository contains one Python pipeline combining the project’s data preparation and Member 2–4 analyses (RQ1–RQ3).

## Requirements

- Python 3.8 or later
- pandas, numpy, matplotlib, seaborn, statsmodels, scikit-learn

Install dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn statsmodels scikit-learn
```

## Input

Place the original `us_college_earnings.csv` in the repository root. The CSV must contain the columns used in the guide: `median_earnings_10yr`, `pct_first_generation`, `pct_pell_grant`, `median_family_income`, `completion_rate`, `undergrad_enrollment`, `control`, `level`, and `region`.

## Run

```bash
python 7005_Group2.py
```
Or specify paths:
```bash
python 7005_Group2.py --input path/to/us_college_earnings.csv --output-dir output
```

## Outputs
- `cleaned_us_college_earnings.csv`, `desc_stats.csv`, `missing_table.csv`
- RQ1: `corr_matrix.csv`, `standardized_beta_rq1.csv`, `fig1_correlation_heatmap.png`, `fig2_binned_bar.png`
- RQ2: `regression_table.csv`, `feature_importance.csv`, `fig3_feature_importance.png`, `fig4_hierarchical.png`
- RQ3: `interaction_results.csv`, `region_program_medians.csv`, `fig5_lineplot_interaction.png`, `fig6_slopegraph.png`
