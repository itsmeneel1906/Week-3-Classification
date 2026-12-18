# Week 3 - Classification

This project trains and compares two machine-learning classifiers to predict whether an online retail transaction was cancelled.

## Project objective

Train and evaluate:

- Logistic Regression
- Random Forest Classifier

The models use transaction information to classify each record as **Cancelled** or **Not Cancelled**, then compare their performance with standard classification metrics.

## Dataset

The input file is `cleaned_online_retail.csv`.

Expected columns include:

| Column | Description |
|---|---|
| `Quantity` | Number of units in the transaction line |
| `UnitPrice` | Price per unit |
| `InvoiceDate` | Date and time of the invoice |
| `Country` | Customer country |
| `IsCancelled` | Cancelled status (`True`, `False`, `1`, `0`, `Yes`, or `No`) |
| `InvoiceNo` | Invoice identifier |
| `LineAmount` | Calculated value of the transaction line |

The script removes records with missing values in `InvoiceDate`, `Quantity`, or `UnitPrice` before training.

## Features

The script creates the following model features:

### Numerical features

- `Quantity`
- `UnitPrice`
- `Month`
- `Weekday`
- `Hour`

### Categorical features

- `Country`

The `InvoiceNo`, `LineAmount`, and target field are excluded from the feature set to prevent target and invoice-related leakage.

## Methodology

1. Load `cleaned_online_retail.csv`.
2. Convert `InvoiceDate` to a datetime value.
3. Convert `IsCancelled` into binary labels:
   - `1` = Cancelled
   - `0` = Not Cancelled
4. Extract month, weekday, and hour features.
5. Split the data into 80% training and 20% testing sets using a fixed random seed and stratified sampling.
6. Preprocess the data:
   - Median imputation and standard scaling for numerical features
   - Most-frequent imputation and one-hot encoding for country
7. Train Logistic Regression and Random Forest models.
8. Evaluate both models with accuracy, precision, recall, F1 score, ROC-AUC, and PR-AUC.
9. Generate comparison charts and confusion matrices.
10. Select the best model based on the highest F1 score.

## Evaluation metrics

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Of the transactions predicted as cancelled, the proportion that were actually cancelled |
| Recall | Of the actually cancelled transactions, the proportion correctly identified |
| F1 Score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish cancelled and not-cancelled transactions across probability thresholds |
| PR-AUC | Precision-recall performance, especially useful for imbalanced classes |

The confusion matrices show true positives, true negatives, false positives, and false negatives for both models.

## Requirements

- Python 3.9 or newer
- pandas
- NumPy
- Matplotlib
- seaborn
- scikit-learn

Install the dependencies:

```powershell
python -m pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to run

Open PowerShell or the terminal in the project directory and run:

```powershell
python classification.py
```

## Generated outputs

Running the script creates:

| Output | Description |
|---|---|
| `classification_comparison.csv` | Metric values for both classifiers |
| `classification_comparison.png` | Bar chart comparing model metrics |
| `classification_confusion_matrices.png` | Side-by-side confusion matrices |

The terminal also displays:

- Classification reports
- Comparison table
- Best model selected by F1 score

## Project structure

```text
Weel 3 - Classification/
|-- classification.py
|-- cleaned_online_retail.csv
|-- classification_comparison.csv
|-- classification_comparison.png
|-- classification_confusion_matrices.png
`-- README.md
```

The three generated output files appear after the script is run.

## Notes

- `class_weight="balanced"` and `class_weight="balanced_subsample"` help account for class imbalance.
- The 20% test split is not included in model fitting.
- `random_state=42` makes the split and Random Forest results reproducible.
- F1 score is used to select the best model because it balances precision and recall.
