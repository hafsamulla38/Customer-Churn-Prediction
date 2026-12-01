
import pandas as pd
from pathlib import Path

# Get the project folder path
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Define input and output file paths
input_file = PROJECT_DIR / "data" / "raw" / "Customer_Churn_Prediction_8000_Records.csv"
output_file = PROJECT_DIR / "data" / "processed" / "cleaned_customer_churn.csv"

# Step 1: Load the original dataset
df = pd.read_csv(input_file)

print("Original Dataset Shape:", df.shape)

# Step 2: Create a copy
df_clean = df.copy()

# Step 3: Handle missing values in OnlineBackup
df_clean.loc[
    df_clean["InternetService"] == "No",
    "OnlineBackup"
] = df_clean.loc[
    df_clean["InternetService"] == "No",
    "OnlineBackup"
].fillna("No internet service")

onlinebackup_mode = df_clean["OnlineBackup"].mode()[0]
df_clean["OnlineBackup"] = df_clean["OnlineBackup"].fillna(
    onlinebackup_mode
)

# Step 4: Handle numerical missing values using median
median_columns = [
    "AvgMonthlyDataUsageGB",
    "SatisfactionScore",
    "DaysSinceLastContact"
]

for column in median_columns:
    df_clean[column] = df_clean[column].fillna(
        df_clean[column].median()
    )

# Step 5: Check duplicate records
print("Duplicate Rows:", df_clean.duplicated().sum())
print(
    "Duplicate Customer IDs:",
    df_clean["CustomerID"].duplicated().sum()
)

# Step 6: Fix data types
df_clean["SatisfactionScore"] = (
    df_clean["SatisfactionScore"].astype(int)
)

df_clean["DaysSinceLastContact"] = (
    df_clean["DaysSinceLastContact"].astype(int)
)

# Step 7: Verify missing values
print("Total Missing Values:", df_clean.isnull().sum().sum())

# Step 8: Verify final dataset
print("Cleaned Dataset Shape:", df_clean.shape)

# Step 9: Save cleaned dataset
df_clean.to_csv(output_file, index=False)

print("Cleaned dataset saved successfully!")
