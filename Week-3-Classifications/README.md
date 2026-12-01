# TrendraxTech AI/ML Internship — Week 3: Classification

## Assignment requirements
1. Train a Decision Tree classifier and compare it with KNN.
2. Print accuracy.
3. Plot confusion matrix.
4. Compare both models.

## Dataset
The assignment PDF does not specify a dataset. This project uses scikit-learn's built-in Breast Cancer Wisconsin Diagnostic dataset (569 samples, 30 numeric features, two classes). No external CSV is required.

## Models
- Decision Tree: `DecisionTreeClassifier(random_state=42)`
- KNN: `KNeighborsClassifier(n_neighbors=5)` with `StandardScaler`

## Evaluation setup
- 80% training / 20% testing
- Stratified split
- `random_state=42`

## Actual results
- Decision Tree accuracy: 0.9123 (91.23%)
- KNN accuracy: 0.9561 (95.61%)
- KNN lead: 4.39 percentage points

## Files
- `week3_classification.ipynb` — notebook with outputs
- `week3_classification.py` — standalone script
- `confusion_matrices.png` — both confusion matrices
- `model_comparison.csv` — accuracy comparison
- `evaluation_results.txt` — results summary

## Setup and run
```bash
pip install pandas matplotlib scikit-learn jupyter
jupyter notebook week3_classification.ipynb
```

Or run:
```bash
python week3_classification.py
```
