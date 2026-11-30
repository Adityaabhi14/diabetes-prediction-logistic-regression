# Diabetes Prediction using Logistic Regression

A simple AIML minor project using the Pima Indians Diabetes dataset. It predicts
`Outcome` (`0` or `1`) from eight measurements using median imputation,
standardization, and balanced logistic regression.

The executed [notebook](diabetes_prediction.ipynb) contains the complete workflow,
visible results, three graphs, a sample prediction, and a conclusion. A one-page
[project report](output/pdf/project_report.pdf) is included.

## Run

Use Python 3.11 or newer. From the project folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python diabetes_prediction.py
```

The script runs offline with the bundled CSV and writes metrics and graphs to
`results/`. To open and rerun the notebook:

```bash
python -m notebook diabetes_prediction.ipynb
```

Example prediction:

```bash
python diabetes_prediction.py --predict 2 120 70 20 80 28 0.4 35
```

Supply values in this order: `Pregnancies`, `Glucose`, `BloodPressure`,
`SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`.
The output is a model class and an uncalibrated class-1 probability, for learning
purposes only. Zero measurements in the five columns listed below are treated
as missing; zero pregnancies remains valid.

## Method and results

- 768 rows, eight input features, and one target; class counts: 500 zeros and 268 ones.
- Replace zeros in glucose, blood pressure, skin thickness, insulin, and BMI with missing values.
- Use a stratified 80/20 split with `random_state=42`: 614 training rows and 154 test rows.
- Fit `SimpleImputer(strategy="median")`, `StandardScaler`, and
  `LogisticRegression(class_weight="balanced", max_iter=1000)` in one pipeline.
- Learn medians and scaling parameters from training rows only; use the default 0.5 decision threshold.

| Metric | Test result |
| --- | ---: |
| Accuracy | 0.734 |
| Precision (class 1) | 0.603 |
| Recall (class 1) | 0.704 |
| F1-score (class 1) | 0.650 |
| ROC-AUC | 0.813 |

Confusion matrix: `[[75, 25], [16, 38]]`. Rows are actual classes `0, 1`;
columns are predicted classes `0, 1`. These are actual results from the included
code, not hardcoded predictions. Exact decimal values are in
[results/metrics.json](results/metrics.json).

![Confusion matrix](results/confusion_matrix.png)
![ROC curve](results/roc_curve.png)
![Standardized coefficients](results/coefficients.png)

Glucose and BMI have the largest positive standardized coefficients in this
split. These describe model associations, not causal effects. The model detects
38 of the 54 class-1 test cases and misses 16. Performance on this small,
historical population does not establish performance on other populations.
This is an educational project, not a medical diagnostic tool.

## Files

```text
diabetes_prediction.ipynb      Executed notebook with visible outputs
diabetes_prediction.py         Training, evaluation, and example prediction
data/diabetes.csv              Bundled dataset
data/README.md                 Data source and checksum
results/                      Metrics, coefficients, and three figures
output/pdf/project_report.pdf  One-page summary
test_diabetes_prediction.py    Four small correctness checks
requirements.txt              Python dependencies
```

Run the checks with `python -m unittest -v`. The submitted outputs were generated
with Python 3.15.0, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, and
Matplotlib 3.11.2. Small numerical differences can occur with other versions.

## Sources

- [Pima Indians Diabetes Database on Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- [Plotly's dataset mirror](https://github.com/plotly/datasets/blob/master/diabetes.csv)
  and [documentation identifying its Kaggle source](https://plotly.com/r/splom/)
- [scikit-learn Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html)
- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
