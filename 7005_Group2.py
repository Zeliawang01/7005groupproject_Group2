"""7005 Group 2 complete analysis pipeline.
Run from the repository root: python 7005_Group2.py
Optional: python 7005_Group2.py --input path/to/us_college_earnings.csv --output-dir output
Dependencies: pandas, numpy, matplotlib, seaborn, statsmodels, scikit-learn
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Use a non-interactive backend so plots save reliably in scripts
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser(description="Run the complete 7005 Group 2 analysis")
parser.add_argument("--input", type=Path, default=Path("us_college_earnings.csv"))
parser.add_argument("--output-dir", type=Path, default=Path("output"))
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

# MEMBER 1 — data preparation and project input
raw = pd.read_csv(args.input)
cols_to_keep = ["median_earnings_10yr", "pct_first_generation", "pct_pell_grant",
                "median_family_income", "completion_rate", "undergrad_enrollment",
                "control", "level", "region"]
df = raw[cols_to_keep].copy()
df["is_private"] = df["control"].apply(lambda x: 1 if "Private" in str(x) else 0)
df["is_4year"] = df["level"].apply(lambda x: 1 if str(x) == "4-year" else 0)
df = df.drop(columns=["control", "level"])
df_clean = df[df["median_family_income"] > 0].copy()
df_clean = df_clean.dropna()
df_clean["log_enrollment"] = np.log(df_clean["undergrad_enrollment"] + 1)
df_clean["income_quartile"] = pd.qcut(
    df_clean["median_family_income"], q=4,
    labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
vars_to_standardize = ["median_family_income", "pct_pell_grant", "pct_first_generation"]
scaler = StandardScaler()
df_clean[[f"{var}_z" for var in vars_to_standardize]] = scaler.fit_transform(df_clean[vars_to_standardize])
df = df_clean
out = args.output_dir
df.to_csv(out / "cleaned_us_college_earnings.csv", index=False)
df.describe(include="all").T.to_csv(out / "desc_stats.csv")
raw.isna().mean().rename("missing_rate").to_csv(out / "missing_table.csv")
print(f"Rows: {len(raw):,} raw -> {len(df):,} cleaned")

# MEMBER 2 — RQ1 baseline relationships (implemented from M2.md specification)
cols = ["median_family_income", "pct_pell_grant", "pct_first_generation", "median_earnings_10yr"]
corr_matrix = df[cols].corr()
corr_matrix.to_csv(out / "corr_matrix.csv")
sns.set_style("whitegrid")
sns.heatmap(corr_matrix, annot=True, cmap="vlag", center=0, fmt=".2f")
plt.tight_layout(); plt.savefig(out / "fig1_correlation_heatmap.png", dpi=300); plt.close()
q_order = ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
sns.barplot(data=df, x="income_quartile", y="median_earnings_10yr", order=q_order, errorbar="se")
plt.tight_layout(); plt.savefig(out / "fig2_binned_bar.png", dpi=300); plt.close()
model_rq1 = smf.ols("median_earnings_10yr ~ median_family_income_z + pct_pell_grant_z + pct_first_generation_z", data=df).fit()
rq1_table = pd.DataFrame({"coefficient": model_rq1.params, "p_value": model_rq1.pvalues})
rq1_table.to_csv(out / "standardized_beta_rq1.csv")

# MEMBER 3 — RQ2 controls and hierarchical models
df["size"] = pd.qcut(df.undergrad_enrollment, 4, labels=["S", "M", "L", "XL"])
df.boxplot(column="completion_rate", by="size", grid=False)
plt.tight_layout(); plt.savefig(out / "m3_completion_by_size.png", dpi=300); plt.close()
df["type"] = df.is_private.map({0: "Public", 1: "Private"})
groups_type = [df.loc[df.type == t, "median_earnings_10yr"].values for t in ["Public", "Private"]]
plt.figure(); plt.violinplot(groups_type, showmedians=True, showextrema=False,
    quantiles=[[0.25, 0.75], [0.25, 0.75]])
plt.xticks([1, 2], ["Public", "Private"]); plt.title("median_earnings_10yr by type")
plt.tight_layout(); plt.savefig(out / "m3_earnings_by_type.png", dpi=300); plt.close()
f1 = "median_earnings_10yr ~ median_family_income + pct_pell_grant + pct_first_generation"
f2 = f1 + " + completion_rate + log_enrollment + is_private + is_4year + C(region)"
m1, m2 = smf.ols(f1, df).fit(), smf.ols(f2, df).fit()
print("Member 3 R2:", m1.rsquared, m2.rsquared)
regression_table = pd.DataFrame({"m1": m1.params, "m2": m2.params})
regression_table["delta"] = regression_table["m2"] - regression_table["m1"]
regression_table.to_csv(out / "regression_table.csv")
features = ["median_family_income", "pct_pell_grant", "pct_first_generation", "completion_rate", "log_enrollment", "is_private", "is_4year"]
df_std = df[features + ["median_earnings_10yr", "region"]].copy()
df_std[features + ["median_earnings_10yr"]] = df_std[features + ["median_earnings_10yr"]].apply(lambda x: (x-x.mean())/x.std())
standardized_coefficients = smf.ols(f2, df_std).fit().params[features].sort_values()
standardized_coefficients.rename("standardized_coefficient").to_csv(out / "feature_importance.csv")
standardized_coefficients.plot.barh(); plt.tight_layout(); plt.savefig(out / "fig3_feature_importance.png", dpi=300); plt.close()
regression_table[["m1", "m2"]].plot.bar(); plt.tight_layout(); plt.savefig(out / "fig4_hierarchical.png", dpi=300); plt.close()

# MEMBER 4 — RQ3 heterogeneity, interaction analysis, region table
q_order = ["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
df["income_quartile"] = pd.Categorical(df["income_quartile"], categories=q_order, ordered=True)
df["Program_Type"] = df["is_4year"].map({0: "2-Year or Less", 1: "4-Year College"})
sns.set_style("whitegrid")
fig, ax = plt.subplots(figsize=(8, 5.2))
sns.lineplot(data=df.sort_values("income_quartile"), x="income_quartile", y="median_earnings_10yr",
    hue="Program_Type", marker="o", markersize=8, linewidth=2.5, err_style="band",
    palette=["#7570b3", "#1b9e77"], ax=ax)
ax.set_title("10-Year Median Earnings by Family Income Quartile & Program Length", fontsize=12, fontweight="bold")
ax.set_xlabel("Family Income Quartile", fontsize=11); ax.set_ylabel("10-Year Median Earnings ($)", fontsize=11)
ax.legend(title="Program Length", loc="upper left")
plt.tight_layout(); plt.savefig(out / "fig5_lineplot_interaction.png", dpi=300); plt.close()
slope_data = (df[df["income_quartile"].isin([q_order[0], q_order[-1]])]
    .groupby(["is_private", "income_quartile"], observed=True)["median_earnings_10yr"].mean()
    .unstack()[[q_order[0], q_order[-1]]])
fig, ax = plt.subplots(figsize=(7.5, 5.2))
colors = {0: "#1f77b4", 1: "#d95f02"}; labels = {0: "Public (is_private=0)", 1: "Private (is_private=1)"}
for priv in [0, 1]:
    y_vals = [slope_data.loc[priv, q_order[0]], slope_data.loc[priv, q_order[-1]]]
    ax.plot([0, 1], y_vals, marker="o", markersize=9, linewidth=3, color=colors[priv], label=labels[priv])
    ax.text(-0.04, y_vals[0], f"${y_vals[0]/1000:.1f}k", ha="right", va="center", fontweight="bold", color=colors[priv], fontsize=11)
    ax.text(1.04, y_vals[1], f"${y_vals[1]/1000:.1f}k", ha="left", va="center", fontweight="bold", color=colors[priv], fontsize=11)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Q1 (Lowest Income)", "Q4 (Highest Income)"], fontsize=11, fontweight="bold")
ax.set_xlim(-0.3, 1.3); ax.set_ylim(22000, 68000); ax.set_ylabel("Mean 10-Year Earnings ($)")
ax.set_title("Public and Private Wealth Return (Q1 vs.Q4)", fontsize=12, fontweight="bold"); ax.legend(loc="upper left")
plt.tight_layout(); plt.savefig(out / "fig6_slopegraph.png", dpi=300); plt.close()
region_table = (df.groupby(["region", "Program_Type"])["median_earnings_10yr"].median().unstack().round(0))
region_table["4yr_Premium"] = region_table["4-Year College"] - region_table["2-Year or Less"]
region_table.to_csv(out / "region_program_medians.csv")
controls = "pct_pell_grant + pct_first_generation + is_private + is_4year + log_enrollment + completion_rate"
mod_A = smf.ols(f"median_earnings_10yr ~ median_family_income * is_private + {controls}", data=df).fit(cov_type="HC3")
mod_B = smf.ols(f"median_earnings_10yr ~ median_family_income * is_4year + {controls}", data=df).fit(cov_type="HC3")
interaction_results = pd.DataFrame({
    "Model": ["Model A (Income x Private)", "Model B (Income x 4-Year)"],
    "Interaction_Term": ["median_family_income:is_private", "median_family_income:is_4year"],
    "Coef": [round(mod_A.params["median_family_income:is_private"], 4), round(mod_B.params["median_family_income:is_4year"], 4)],
    "Robust_SE": [round(mod_A.bse["median_family_income:is_private"], 4), round(mod_B.bse["median_family_income:is_4year"], 4)],
    "P_Value": [f"{mod_A.pvalues['median_family_income:is_private']:.4f}", f"{mod_B.pvalues['median_family_income:is_4year']:.4e}"],
    "R_Squared": [round(mod_A.rsquared, 4), round(mod_B.rsquared, 4)]})
interaction_results.to_csv(out / "interaction_results.csv", index=False)
print("Completed. Results and figures saved to:", out.resolve())
