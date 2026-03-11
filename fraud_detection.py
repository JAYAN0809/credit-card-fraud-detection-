import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# 1. Load datasets
train_df = pd.read_csv("fraudTrain.csv")
test_df = pd.read_csv("fraudTest.csv")

print("Train data loaded successfully")
print("Test data loaded successfully")

# 2. Drop unnecessary columns
drop_columns = [
    "Unnamed: 0",
    "trans_date_trans_time",
    "cc_num",
    "first",
    "last",
    "street",
    "city",
    "state",
    "zip",
    "dob",
    "trans_num"
]

train_df = train_df.drop(columns=drop_columns, errors="ignore")
test_df = test_df.drop(columns=drop_columns, errors="ignore")

print("Unnecessary columns dropped")

# 3. Create distance feature
train_df["distance"] = np.sqrt(
    (train_df["lat"] - train_df["merch_lat"]) ** 2 +
    (train_df["long"] - train_df["merch_long"]) ** 2
)

test_df["distance"] = np.sqrt(
    (test_df["lat"] - test_df["merch_lat"]) ** 2 +
    (test_df["long"] - test_df["merch_long"]) ** 2
)

print("Distance feature created")

# 4. Fill missing values
for col in train_df.columns:
    if pd.api.types.is_numeric_dtype(train_df[col]):
        train_df[col] = train_df[col].fillna(train_df[col].median())
        test_df[col] = test_df[col].fillna(test_df[col].median())
    else:
        train_df[col] = train_df[col].fillna("Unknown")
        test_df[col] = test_df[col].fillna("Unknown")

print("Missing values handled")

# 5. Encode categorical columns
categorical_columns = train_df.select_dtypes(include=["object", "string"]).columns

for col in categorical_columns:
    if col != "is_fraud":
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
        le.fit(combined)

        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))

print("Categorical columns encoded successfully")

# 6. Split features and target
X_train = train_df.drop("is_fraud", axis=1)
y_train = train_df["is_fraud"]

X_test = test_df.drop("is_fraud", axis=1)
y_test = test_df["is_fraud"]

print("Feature and target split completed")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# 7. Apply SMOTE
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("SMOTE applied successfully")
print("Before SMOTE:")
print(y_train.value_counts())
print("After SMOTE:")
print(y_train_smote.value_counts())

# 8. Train XGBoost model
model = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    n_jobs=-1,
    eval_metric="logloss"
)

model.fit(X_train_smote, y_train_smote)

print("XGBoost model trained successfully")

# 9. Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# 10. Set threshold
threshold = 0.9
y_pred = (y_prob > threshold).astype(int)

print(f"\nThreshold used: {threshold}")

# 11. Evaluate
print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

import matplotlib.pyplot as plt
from xgboost import plot_importance

print("\nGenerating Feature Importance Plot...")

plt.figure(figsize=(10,7))
plot_importance(model, max_num_features=10)
plt.title("Top Features for Fraud Detection")
plt.show()