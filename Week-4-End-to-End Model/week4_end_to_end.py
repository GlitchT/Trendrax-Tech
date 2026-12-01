from pathlib import Path
import pickle
import gzip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = Path("train.csv")
TARGET_COLUMN = "SalePrice"

if not DATA_FILE.exists():
    raise FileNotFoundError("Place Kaggle's train.csv in this folder before running.")

df = pd.read_csv(DATA_FILE)
y = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
valid = y.notna()
df, y = df.loc[valid].copy(), y.loc[valid]
X = df.drop(columns=[TARGET_COLUMN, "Id"], errors="ignore")

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=300, random_state=42, n_jobs=-1
    ))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print(f"MAE: {mae:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2: {r2:.4f}")

# Feature importance from the fitted Random Forest.
feature_names = model.named_steps["preprocessor"].get_feature_names_out()
importances = model.named_steps["regressor"].feature_importances_
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)
importance_df.to_csv("feature_importance.csv", index=False)

top = importance_df.head(15).sort_values("Importance")
plt.figure(figsize=(10, 7))
plt.barh(top["Feature"], top["Importance"])
plt.xlabel("Feature Importance")
plt.title("Top 15 Feature Importances — Random Forest")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=160)
plt.show()

pd.DataFrame({
    "Actual Price": y_test.to_numpy(),
    "Predicted Price": predictions,
    "Absolute Error": np.abs(y_test.to_numpy() - predictions)
}).to_csv("house_price_predictions.csv", index=False)

# Save the full pipeline (preprocessing + model) with pickle.
with gzip.open("house_price_model.pkl.gz", "wb", compresslevel=9) as file:
    pickle.dump(model, file)

# Verify that the compressed saved model can be loaded and used.
with gzip.open("house_price_model.pkl.gz", "rb") as file:
    loaded_model = pickle.load(file)
print("Saved model reloaded. Sample predictions:",
      loaded_model.predict(X_test.iloc[:5]))
