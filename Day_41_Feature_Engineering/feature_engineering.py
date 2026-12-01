
import pandas as pd
import numpy as np

# Load cleaned dataset
df = pd.read_csv("../data/processed/cleaned_customer_churn.csv")

# 1. Create Tenure Group
df["Tenure_Group"] = pd.cut(
    df["TenureMonths"],
    bins=[-1, 12, 36, float("inf")],
    labels=["New", "Medium", "Long-term"]
)

# 2. Create Spending Category
q1 = df["MonthlyCharges"].quantile(0.25)
q3 = df["MonthlyCharges"].quantile(0.75)

df["Spending_Category"] = pd.cut(
    df["MonthlyCharges"],
    bins=[-float("inf"), q1, q3, float("inf")],
    labels=["Low Spending", "Medium Spending", "High Spending"]
)

# 3. Create Usage Category
usage_q1 = df["AvgMonthlyDataUsageGB"].quantile(0.25)
usage_q3 = df["AvgMonthlyDataUsageGB"].quantile(0.75)

df["Usage_Category"] = pd.cut(
    df["AvgMonthlyDataUsageGB"],
    bins=[-float("inf"), usage_q1, usage_q3, float("inf")],
    labels=["Low Usage", "Medium Usage", "High Usage"]
)

# 4. Create Engagement Score
df["Data_Usage_Rank"] = df["AvgMonthlyDataUsageGB"].rank(pct=True)
df["Monthly_Calls_Rank"] = df["AvgMonthlyCalls"].rank(pct=True)

df["Engagement_Score"] = (
    (df["Data_Usage_Rank"] + df["Monthly_Calls_Rank"]) / 2
) * 100

df["Engagement_Score"] = df["Engagement_Score"].round(2)

# Remove intermediate columns
df.drop(
    columns=["Data_Usage_Rank", "Monthly_Calls_Rank"],
    inplace=True
)

# Save feature-engineered dataset
df.to_csv("feature_engineered_data.csv", index=False)

print("Feature engineering completed successfully!")
print("Final Dataset Shape:", df.shape)