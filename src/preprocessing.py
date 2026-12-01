
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Step 1: Load the feature-engineered dataset
df = pd.read_csv(
    "../Day_41_Feature_Engineering/feature_engineered_data.csv"
)

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Step 2: Separate features and target
X = df.drop(columns=["Churn", "CustomerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

# Step 3: Identify numerical and categorical features
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns

print("Numerical Features:", len(numeric_features))
print("Categorical Features:", len(categorical_features))

# Step 4: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Step 5: Create numerical preprocessing pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Step 6: Create categorical preprocessing pipeline
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Step 7: Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Step 8: Create complete preprocessing pipeline
full_preprocessing_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor)
])

# Step 9: Fit on training data and transform
X_train_preprocessed = full_preprocessing_pipeline.fit_transform(X_train)

# Transform test data using the same fitted pipeline
X_test_preprocessed = full_preprocessing_pipeline.transform(X_test)

# Step 10: Save the fitted pipeline
joblib.dump(
    full_preprocessing_pipeline,
    "preprocessing_pipeline.pkl"
)

# Step 11: Display final results
print("\nPreprocessing Completed Successfully!")
print("Training Data Shape:", X_train_preprocessed.shape)
print("Testing Data Shape:", X_test_preprocessed.shape)
print("Pipeline Saved Successfully!")
