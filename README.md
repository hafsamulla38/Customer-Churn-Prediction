# Customer Churn Prediction Using Machine Learning

## 1. Project Overview

Customer Churn Prediction is a Machine Learning project developed to identify customers who are likely to stop using a company's services.

The project analyzes customer information, service details, billing information, usage patterns, and satisfaction scores to predict the possibility of customer churn.

Three Machine Learning classification algorithms were implemented, evaluated, and compared:

- Logistic Regression
- Decision Tree
- Random Forest

Random Forest was selected as the final model because it achieved the highest F1-score among the three evaluated models.

The project also generates churn probabilities and categorizes customers into Low, Medium, and High risk groups.

---

## 2. Business Problem

Customer churn is one of the major challenges faced by subscription-based businesses.

When customers stop using a company's services, the business may experience revenue loss and reduced customer retention.

Identifying customers who are likely to leave can help businesses take preventive actions, improve customer satisfaction, and develop better customer-retention strategies.

This project uses Machine Learning techniques to identify customers who may have a higher probability of leaving the service.

---

## 3. Project Objectives

The main objectives of this project are:

- Understand and analyze customer data.
- Identify patterns and factors associated with customer churn.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Perform statistical analysis.
- Create meaningful features using feature engineering.
- Develop multiple Machine Learning classification models.
- Evaluate model performance using different metrics.
- Perform hyperparameter tuning.
- Select the best-performing model.
- Generate customer churn predictions.
- Categorize customers based on their predicted churn risk.

---

## 4. Dataset Description

The project uses a company-provided dataset named `customer_churn.csv`.

### Dataset Information

| Description | Details |
|---|---|
| Dataset Name | customer_churn.csv |
| Total Records | 8,000 |
| Total Columns (Feature-Engineered Dataset) | 31 |
| Customer Identifier | CustomerID |
| Target Variable | Churn |
| Problem Type | Binary Classification |

### Target Variable

The target variable is `Churn`, which contains two categories:

- **No:** Customer retained.
- **Yes:** Customer churned.

### Customer Distribution

| Customer Category | Count | Percentage |
|---|---:|---:|
| Retained Customers | 6,560 | 82% |
| Churned Customers | 1,440 | 18% |
| Total | 8,000 | 100% |

`CustomerID` is used for customer identification and is excluded from model training.

---

## 5. Technologies and Tools Used

| Technology / Tool | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and model evaluation |
| Jupyter Notebook | Data analysis and experimentation |
| Joblib | Saving and loading trained models |
| Git | Version control |
| GitHub | Project repository |
| VS Code | Code development |

---

## 6. Project Folder Structure

The project is organized into different folders to maintain the dataset, notebooks, source code, trained models, and reports.

```text
Customer_Churn_Prediction/
│
├── data/
│   ├── raw/
│   │   └── customer_churn.csv
│   │
│   └── processed/
│       └── cleaned_customer_churn.csv
│
├── notebooks/
│   ├── 01_Dataset_Profiling.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Churn_EDA.ipynb
│   ├── 04_Statistical_Analysis.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Preprocessing.ipynb
│   ├── 07_Train_Test_Split.ipynb
│   ├── 08_Logistic_Regression.ipynb
│   ├── 09_Decision_Tree.ipynb
│   ├── 10_Random_Forest.ipynb
│   ├── 11_Model_Evaluation.ipynb
│   ├── 12_Hyperparameter_Tuning.ipynb
│   └── 13_Feature_Importance.ipynb
│
├── src/
│   ├── clean_data.py
│   ├── preprocessing.py
│   ├── predict_churn.py
│   └── validate_model.py
│
├── models/
│   ├── best_logistic_regression.pkl
│   ├── best_decision_tree.pkl
│   ├── best_random_forest.pkl
│   ├── final_model.pkl
│   └── preprocessing_pipeline.pkl
│
├── reports/
│   ├── customer_churn_predictions.csv
│   └── Model_Comparison.csv
│
├── Presentation/
│
├── README.md
└── requirements.txt
```

---

## 7. Data Cleaning and Preparation

Data cleaning was performed to understand the dataset and prepare it for further analysis.

The following activities were included:

- Dataset inspection.
- Checking dataset dimensions.
- Identifying data types.
- Checking missing values.
- Checking duplicate records.
- Examining numerical and categorical variables.
- Preparing data for further analysis.

These steps helped prepare the dataset for exploratory analysis and model development.

---

## 8. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand customer behavior and identify patterns related to churn.

The analysis included:

- Overall churn distribution.
- Customer tenure analysis.
- Monthly charges analysis.
- Contract type analysis.
- Customer satisfaction analysis.
- Customer service usage analysis.
- Comparison between retained and churned customers.

EDA helped identify important customer characteristics and understand how different variables relate to churn.

---

## 9. Feature Engineering

Feature engineering was performed to create additional meaningful features from existing customer information.

The following features were created:

| Feature | Description |
|---|---|
| Tenure_Group | Groups customers based on their tenure |
| Spending_Category | Represents customer spending levels |
| Usage_Category | Represents customer usage levels |
| Engagement_Score | Represents customer engagement patterns |

These features provide additional information about customer behavior and help the Machine Learning models identify useful patterns.

---

## 10. Data Preprocessing

Data preprocessing was performed before training the Machine Learning models.

### Numerical Feature Processing

- SimpleImputer with median strategy.
- StandardScaler for feature scaling.

### Categorical Feature Processing

- SimpleImputer with most frequent strategy.
- OneHotEncoder for categorical variable encoding.

A Scikit-learn `ColumnTransformer` and `Pipeline` were used to combine the preprocessing steps.

### Train-Test Split

The dataset was divided into training and testing sets using an 80:20 split.

| Dataset | Records |
|---|---:|
| Training Data | 6,400 |
| Testing Data | 1,600 |
| Total | 8,000 |

The following parameters were used:

- Test size: 20%
- Random state: 42
- Stratification: Enabled

Stratification helped maintain the target class distribution in both training and testing datasets.

---

## 11. Machine Learning Workflow

The project followed a structured Machine Learning workflow:

1. Dataset understanding.
2. Data cleaning.
3. Exploratory Data Analysis.
4. Statistical analysis.
5. Feature engineering.
6. Data preprocessing.
7. Train-test splitting.
8. Logistic Regression model development.
9. Decision Tree model development.
10. Random Forest model development.
11. Model evaluation.
12. Hyperparameter tuning.
13. Feature importance analysis.
14. Final model selection.
15. Customer churn prediction.
16. Model validation.

---

## 12. Machine Learning Algorithms Implemented

Three classification algorithms were implemented.

### 1. Logistic Regression

Logistic Regression is a classification algorithm that estimates the probability of an outcome.

In this project, it was used to estimate whether a customer is likely to churn or remain with the service.

### 2. Decision Tree

Decision Tree is a tree-based Machine Learning algorithm that makes predictions using a series of decision rules.

It divides data into smaller groups based on feature values and uses these decisions to predict customer churn.

### 3. Random Forest

Random Forest is an ensemble Machine Learning algorithm that combines multiple decision trees.

It uses the predictions of multiple trees to produce a final prediction.

It was selected as the final model based on its F1-score performance.

---

## 13. Model Evaluation Metrics

The following evaluation metrics were used to measure model performance.

**Accuracy:** Measures the percentage of total predictions that are correct.

**Precision:** Measures how many customers predicted as churn actually belong to the churn class.

**Recall:** Measures how many actual churned customers were correctly identified.

**F1-score:** Represents the balance between precision and recall.

**ROC-AUC:** Measures how well the model distinguishes between churned and retained customers across classification thresholds.

These metrics provide a better understanding of model performance than accuracy alone.

---

## 14. Model Comparison

After training and evaluating all three models, their performance was compared.

### Final Model Evaluation Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 85.88% | 72.79% | 34.38% | 0.4670 | 0.8567 |
| Decision Tree | 76.19% | 40.57% | 69.44% | 0.5122 | 0.7934 |
| Random Forest | 81.56% | 48.97% | 57.99% | 0.5310 | 0.8169 |

### Model Comparison Observations

- Logistic Regression achieved the highest accuracy, precision, and ROC-AUC.
- Decision Tree achieved the highest recall.
- Random Forest achieved the highest F1-score.

Random Forest provided the best balance between precision and recall based on the F1-score.

---

## 15. Hyperparameter Tuning and Final Model Selection

Hyperparameter tuning was performed to improve model performance.

The following techniques were used:

- GridSearchCV.
- RandomizedSearchCV.
- StratifiedKFold with 5 folds.
- F1-score as the model selection scoring metric.

The Random Forest model achieved an approximate cross-validation F1-score of 0.529.

### Final Model

**Selected Algorithm:** Random Forest

**Test F1-score:** 0.5310

The Random Forest model was selected because it achieved the highest F1-score among the evaluated models.

The final trained pipeline, containing preprocessing and classification steps, was saved as:

`models/final_model.pkl`

---

## 16. Important Features

Feature importance analysis was performed using the trained Random Forest model.

The following features were among the most influential:

| Feature | Importance |
|---|---:|
| ContractType - Month-to-month | 0.129419 |
| SatisfactionScore | 0.091657 |
| ContractType - Two year | 0.059200 |
| TenureMonths | 0.057504 |
| TotalCharges | 0.056583 |
| ContractType - One year | 0.049431 |
| MonthlyCharges | 0.044133 |
| Engagement_Score | 0.038388 |
| AvgMonthlyCalls | 0.038384 |
| DaysSinceLastContact | 0.036525 |

These values represent the model's feature importance scores. They describe how the model uses the features and do not establish that a feature directly causes customer churn.

---

## 17. Customer Churn Prediction and Risk Categorization

The final Random Forest pipeline was used to generate churn predictions for 8,000 customer records.

The prediction output includes:

- CustomerID
- Predicted_Churn_Probability
- Predicted_Class
- Risk_Category

### Risk Categorization

Customers were classified into three risk categories using the following project-specific thresholds:

| Churn Probability | Risk Category |
|---|---|
| Below 30% | Low Risk |
| 30% to below 60% | Medium Risk |
| 60% or above | High Risk |

### Prediction Distribution

| Risk Category | Customers | Percentage |
|---|---:|---:|
| Low Risk | 4,160 | 52.00% |
| Medium Risk | 2,569 | 32.11% |
| High Risk | 1,271 | 15.89% |
| Total | 8,000 | 100% |

### Prediction Output

The generated predictions were saved in:

`reports/customer_churn_predictions.csv`

The predicted probabilities are estimates produced by the Machine Learning model. They are not guarantees that a customer will or will not churn.

---

## 18. Final Model Validation

The final model was validated using the original stratified 80:20 train-test split.

### Validation Details

| Validation Item | Result |
|---|---|
| Model Loading | Successful |
| Dataset Loading | Successful |
| Training Records | 6,400 |
| Testing Records | 1,600 |
| Model Input Features | 29 |
| Probability Validation | Passed |

### Validation Metrics

| Metric | Result |
|---|---:|
| Accuracy | 81.56% |
| Precision | 48.97% |
| Recall | 57.99% |
| F1-score | 0.5310 |
| ROC-AUC | 0.8169 |

The validation metrics matched the previously recorded Day 48 model evaluation results.

---

## 19. How to Run the Project

Follow these steps to run the project in your local environment.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd Customer_Churn_Prediction
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run Customer Churn Predictions

```bash
python src/predict_churn.py
```

This script loads the trained model and feature-engineered dataset, generates churn predictions, calculates churn probabilities, assigns risk categories, and saves the output CSV file.

### Step 5: Validate the Final Model

```bash
python src/validate_model.py
```

This script recreates the original train-test split and calculates the final model evaluation metrics.

**Note:** The project scripts require the trained model files and the feature-engineered dataset at their expected locations. The company-provided dataset and trained model artifacts may not be available in the public repository due to data privacy and ownership restrictions.

---

## 20. Project Limitations

- Model performance depends on the quality and availability of customer data.
- Predictions may not be equally accurate for every customer.
- Customer behavior can change over time.
- The model may produce false positive and false negative predictions.
- The risk thresholds used in this project are project-specific.
- Feature importance identifies model patterns but does not prove causation.
- The model requires further evaluation before being used in a real business environment.

---

## 21. Future Scope

The project can be improved further through the following enhancements:

- Experimenting with additional Machine Learning algorithms.
- Improving churn detection while maintaining acceptable precision.
- Testing the model on larger and more recent datasets.
- Developing a web application for customer churn prediction.
- Creating an interactive Power BI dashboard.
- Integrating predictions into a customer-management system.
- Monitoring model performance over time.
- Retraining the model with updated customer information.

---

## 22. Conclusion

This project demonstrates how Machine Learning can be applied to customer data to predict potential customer churn.

The project covers the complete Machine Learning workflow, including data understanding, cleaning, exploratory data analysis, feature engineering, preprocessing, model development, hyperparameter tuning, model evaluation, feature importance analysis, prediction generation, and final validation.

Three classification algorithms were implemented and compared.

Random Forest was selected as the final model because it achieved the highest F1-score of 0.5310 among the evaluated models.

The final solution generates customer churn probabilities and categorizes customers into Low, Medium, and High risk groups.

This approach can help businesses identify customers who may require additional attention and support customer-retention planning.

---

## 23. Project Status

**Status: Completed**

The project includes:

- Dataset analysis and preparation.
- Exploratory Data Analysis.
- Feature engineering.
- Machine Learning model development.
- Hyperparameter tuning.
- Model comparison and evaluation.
- Feature importance analysis.
- Customer churn prediction.
- Risk categorization.
- Final model validation.
- Project documentation and presentation.

---

## 24. Data Privacy

The original dataset used in this project was provided for internship purposes.

Company-provided customer data, confidential information, credentials, and unauthorized company-owned files should not be shared publicly.

Only approved and non-confidential project materials should be uploaded to a public repository.

---

## Author

**Hafsa Bashir Mulla**

**Qualification:** B.Tech - Computer Science and Engineering (AI & ML)

**Project Title:** Customer Churn Prediction Using Machine Learning

**Domain:** Data Science and Machine Learning

