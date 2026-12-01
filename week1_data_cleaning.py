import pandas as pd
from pathlib import Path

# Keep titanic.csv in the same folder as this notebook.
csv_path = Path("titanic.csv")
if not csv_path.exists():
    raise FileNotFoundError(
        "Place the Titanic dataset CSV named 'titanic.csv' in the same folder as this notebook."
    )

df = pd.read_csv(csv_path)

print("Original dataset shape:", df.shape)
print("\\nMissing values before cleaning:")
print(df.isnull().sum())

# 1. Fill null values
# Numerical columns: fill with median (robust to outliers).
for column in df.select_dtypes(include="number").columns:
    df[column] = df[column].fillna(df[column].median())

# Categorical columns: fill with the most frequent value.
for column in df.select_dtypes(include=["object", "category"]).columns:
    mode_values = df[column].mode(dropna=True)
    fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
    df[column] = df[column].fillna(fill_value)

print("\\nMissing values after cleaning:")
print(df.isnull().sum())

# 2. Encode Sex and Embarked
# Map Sex to binary values and one-hot encode Embarked.
if "Sex" in df.columns:
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1}).fillna(df["Sex"])

if "Embarked" in df.columns:
    embarked_dummies = pd.get_dummies(
        df["Embarked"], prefix="Embarked", dtype=int
    )
    df = pd.concat([df.drop(columns=["Embarked"]), embarked_dummies], axis=1)

print("\\nDataset after encoding:")
print(df.head())

# 3. Show descriptive statistics
print("\\nDescriptive statistics:")
print(df.describe())

# Save the cleaned dataset for submission.
df.to_csv("titanic_cleaned.csv", index=False)
print("\\nSaved cleaned dataset as titanic_cleaned.csv")
