from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Put your house-price CSV in this folder as house_prices.csv.
DATA_FILE = Path("train.csv")
TARGET_COLUMN = "SalePrice"  # Change this if your CSV uses another target column.

if not DATA_FILE.exists():
    raise FileNotFoundError("Add your dataset as train.csv in this folder.")

df = pd.read_csv(DATA_FILE)
if TARGET_COLUMN not in df.columns:
    raise ValueError(f"Target '{TARGET_COLUMN}' not found. Columns: {list(df.columns)}")

df = df.dropna(subset=[TARGET_COLUMN]).copy()
y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
valid = y.notna()
df, y = df.loc[valid].copy(), y.loc[valid]

drop_cols = [TARGET_COLUMN] + [c for c in ["Id", "ID", "id"] if c in df.columns]
X = df.drop(columns=drop_cols)
numeric = X.select_dtypes(include="number").columns.tolist()
categorical = X.select_dtypes(exclude="number").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# 1. 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"Training rows: {len(X_train)} | Testing rows: {len(X_test)}")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# 2. Report MAE and R2
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Absolute Error (MAE): {mae:,.2f}")
print(f"R-squared (R2): {r2:.4f}")

# 3. Plot actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.65)
low, high = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
plt.plot([low, high], [low, high], "r--", label="Perfect prediction")
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices — Linear Regression")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()

pd.DataFrame({"Actual Price": y_test.to_numpy(), "Predicted Price": y_pred}).to_csv(
    "house_price_predictions.csv", index=False
)
