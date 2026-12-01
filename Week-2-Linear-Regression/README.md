# TrendraxTech AI/ML Internship — Week 2: Linear Regression

## Assignment
Predict house prices using Linear Regression.

### Requirements completed
- 80/20 train-test split
- MAE and R2 evaluation
- Actual vs predicted plot

## Dataset
Kaggle House Prices `train.csv` — 1,460 rows and 81 original columns.
Place `train.csv` in the same folder as the notebook/script to rerun.

## Model and preprocessing
- Model: scikit-learn LinearRegression
- Numeric missing values: median imputation
- Categorical missing values: most-frequent imputation
- Categorical features: one-hot encoding
- Identifier `Id` excluded from features
- Test split: 20%, random_state=42

## Evaluation results
- Training rows: 1168
- Testing rows: 292
- MAE: 20,470.60
- R2: 0.8723

## Files
- `week2_linear_regression.ipynb` — notebook
- `week2_linear_regression.py` — Python script
- `actual_vs_predicted.png` — generated chart
- `house_price_predictions.csv` — test predictions
- `evaluation_results.txt` — evaluation summary

## Install and run
```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook week2_linear_regression.ipynb
```

Keep `train.csv` beside the notebook. The dataset itself is not included in this package; add it locally when running.
