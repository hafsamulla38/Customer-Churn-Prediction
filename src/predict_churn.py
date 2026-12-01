
from pathlib import Path
import pandas as pd
import joblib

# Step 1: Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Step 2: Load the trained Random Forest pipeline
MODEL_PATH = PROJECT_DIR / "models" / "final_model.joblib"

model = joblib.load(MODEL_PATH)

print("Final Model Loaded Successfully!")

# Step 3: Load the feature-engineered dataset
DATA_PATH = (
    PROJECT_DIR
    / "Day_41_Feature_Engineering"
    / "feature_engineered_data.csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Step 4: Separate CustomerID and model input features
customer_ids = df["CustomerID"].copy()

expected_columns = list(model.feature_names_in_)

missing_columns = [
    col for col in expected_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required model features: {missing_columns}"
    )

X = df[expected_columns].copy()

print("Input Features:", X.shape[1])

# Step 5: Generate churn predictions and probabilities
predictions = model.predict(X)
probabilities = model.predict_proba(X)[:, 1]

# Step 6: Assign risk categories
risk_categories = []

for probability in probabilities:
    if probability < 0.30:
        risk_categories.append("Low")
    elif probability < 0.60:
        risk_categories.append("Medium")
    else:
        risk_categories.append("High")

# Step 7: Create the final prediction report
results = pd.DataFrame({
    "CustomerID": customer_ids,
    "Predicted_Churn_Probability": probabilities,
    "Predicted_Class": [
        "Churn" if value == 1 else "No Churn"
        for value in predictions
    ],
    "Risk_Category": risk_categories
})

# Step 8: Validate probabilities
if not results["Predicted_Churn_Probability"].between(0, 1).all():
    raise ValueError("Invalid churn probabilities detected!")

# Step 9: Save prediction results
OUTPUT_DIR = PROJECT_DIR / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "customer_churn_predictions.csv"

results.to_csv(OUTPUT_PATH, index=False)

# Step 10: Display results
print("\nCustomer Churn Predictions Generated Successfully!")
print("Total Predictions:", len(results))

print("\nFirst 10 Predictions:")
print(results.head(10).to_string(index=False))

print("\nRisk Category Distribution:")
print(results["Risk_Category"].value_counts())

print("\nProbability Validation: Passed")
print("Prediction File Saved At:", OUTPUT_PATH)
