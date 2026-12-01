# AI / Machine Learning Internship — Week 1: Data Cleaning

**Organization:** TrendraxTech  
**Task:** Clean the Titanic dataset using Python and pandas.

## Objective
Prepare the Titanic CSV dataset for analysis by handling missing values, encoding the `Sex` and `Embarked` columns, and generating descriptive statistics.

## Work completed
1. Loaded the CSV dataset with `pandas.read_csv()`.
2. Inspected missing values with `df.isnull().sum()`.
3. Filled missing numerical values using each column's median.
4. Filled missing categorical values using each column's mode.
5. Encoded `Sex` as `male = 0` and `female = 1`.
6. One-hot encoded `Embarked` into indicator columns.
7. Displayed descriptive statistics using `df.describe()`.
8. Exported the cleaned data to `titanic_cleaned.csv`.

## Files
- `week1_data_cleaning.ipynb` — step-by-step Jupyter Notebook.
- `week1_data_cleaning.py` — standalone Python script.
- `titanic.csv` — input dataset (add this file before running).
- `titanic_cleaned.csv` — generated output after running the notebook or script.

## Requirements
- Python 3
- pandas
- Jupyter Notebook (for the `.ipynb` file)

Install dependencies:

```bash
pip install pandas jupyter
```

## How to run
1. Download the Titanic CSV dataset.
2. Place it in this folder and rename it to `titanic.csv`.
3. Open a terminal in this folder.
4. Run either:

```bash
jupyter notebook week1_data_cleaning.ipynb
```

or:

```bash
python week1_data_cleaning.py
```

The script creates `titanic_cleaned.csv` in the same folder.

## Notes
- Median imputation is used for numerical columns.
- Mode imputation is used for categorical columns.
- `Embarked` is one-hot encoded, so the original column is replaced by indicator columns.
- The exact descriptive-statistics output depends on the Titanic CSV version used.

## Author
Add your name here.
