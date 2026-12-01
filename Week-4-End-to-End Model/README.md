# TrendraxTech AI/ML Internship — Week 4
## Mini Project: End-to-End House Price Prediction

### Objective
Build, evaluate, interpret, and save a machine learning model that predicts residential house sale prices.

### Dataset
Kaggle House Prices — `train.csv` (1,460 records). The target column is `SalePrice`. The identifier column `Id` is excluded from model inputs.

### Model
Random Forest Regressor with 300 trees (`n_estimators=300`, `random_state=42`).

### Preprocessing
- Numerical missing values: median imputation.
- Categorical missing values: most-frequent imputation.
- Categorical features: one-hot encoding.
- Preprocessing and estimator are combined in a single scikit-learn Pipeline.

### Evaluation
An 80/20 train-test split was used (`random_state=42`).

- MAE: 17,350.76
- RMSE: 28,376.65
- R²: 0.8950

### Feature importance
Feature importance is extracted from the fitted Random Forest model after preprocessing. See `feature_importance.png` for the top 15 features and `feature_importance.csv` for the full ranking. Feature importance indicates model reliance, not causation.

### Pickle model
The complete pipeline is saved as gzip-compressed pickle `house_price_model.pkl.gz` to keep the GitHub file below the 25 MB browser-upload limit. It includes both preprocessing and the trained Random Forest estimator. The compressed file was reloaded and used for sample predictions. Load it with `gzip.open(..., 'rb')` and `pickle.load(...)`.

**Security note:** Only load pickle files from trusted sources. Pickle files can execute code during loading.

### Files
- `week4_end_to_end.ipynb` — notebook walkthrough.
- `week4_end_to_end.py` — standalone training script.
- `house_price_model.pkl.gz` — gzip-compressed trained model pipeline.
- `feature_importance.png` — feature-importance chart.
- `feature_importance.csv` — full feature-importance values.
- `house_price_predictions.csv` — test-set predictions.
- `evaluation_results.txt` — evaluation summary.

### Setup
```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

Place the Kaggle `train.csv` file in this directory and run:
```bash
jupyter notebook week4_end_to_end.ipynb
```
or:
```bash
python week4_end_to_end.py
```

### Reproducibility
The train-test split and model use `random_state=42`. Results may vary if the dataset or model configuration changes.


### Loading the compressed model
```python
import gzip
import pickle

with gzip.open("house_price_model.pkl.gz", "rb") as file:
    model = pickle.load(file)
```
