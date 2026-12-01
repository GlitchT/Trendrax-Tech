import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Load a built-in binary classification dataset.
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

# 80/20 split; stratify keeps class proportions similar in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Train Decision Tree.
decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)
dt_predictions = decision_tree.predict(X_test)

# Train KNN. Scaling is important because KNN uses distances.
knn = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])
knn.fit(X_train, y_train)
knn_predictions = knn.predict(X_test)

# 1. Print accuracy.
dt_accuracy = accuracy_score(y_test, dt_predictions)
knn_accuracy = accuracy_score(y_test, knn_predictions)
print(f"Decision Tree Accuracy: {dt_accuracy:.4f} ({dt_accuracy:.2%})")
print(f"KNN Accuracy: {knn_accuracy:.4f} ({knn_accuracy:.2%})")

# 2. Plot confusion matrices for both models.
dt_cm = confusion_matrix(y_test, dt_predictions)
knn_cm = confusion_matrix(y_test, knn_predictions)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ConfusionMatrixDisplay(dt_cm, display_labels=data.target_names).plot(
    ax=axes[0], cmap="Blues", colorbar=False
)
axes[0].set_title(f"Decision Tree — {dt_accuracy:.2%}")
ConfusionMatrixDisplay(knn_cm, display_labels=data.target_names).plot(
    ax=axes[1], cmap="Greens", colorbar=False
)
axes[1].set_title(f"KNN (k=5) — {knn_accuracy:.2%}")
plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=160, bbox_inches="tight")
plt.show()

# 3. Compare both models.
comparison = pd.DataFrame({
    "Model": ["Decision Tree", "KNN (k=5)"],
    "Accuracy": [dt_accuracy, knn_accuracy]
})
print("\nModel Comparison:")
print(comparison.to_string(index=False))
comparison.to_csv("model_comparison.csv", index=False)
