"""A small, reproducible logistic regression project for the Pima dataset."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
    "BMI", "DiabetesPedigreeFunction", "Age",
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
RANDOM_STATE = 42


def load_data(path=ROOT / "data" / "diabetes.csv"):
    """Read the bundled CSV and check its schema before training."""
    data = pd.read_csv(path)
    required = FEATURES + ["Outcome"]
    if set(data.columns) != set(required):
        raise ValueError("CSV must contain the eight input columns and Outcome.")
    if set(data["Outcome"].dropna().unique()) != {0, 1} or data["Outcome"].isna().any():
        raise ValueError("Outcome must contain both classes, 0 and 1, without missing values.")
    prepare_features(data)
    return data[required]


def prepare_features(data):
    """Replace missing-measurement zeros without learning from any rows."""
    features = data.loc[:, FEATURES].astype(float).copy()
    values = features.to_numpy()
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError("Input measurements must be nonnegative finite numbers or missing.")
    features[ZERO_AS_MISSING] = features[ZERO_AS_MISSING].replace(0, np.nan)
    return features


def build_model():
    """Fit imputation and scaling inside the training pipeline to avoid leakage."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
        )),
    ])


def evaluate_model(model, features, target):
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1_score": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }
    return metrics, predictions, probabilities


def get_coefficients(model):
    return pd.DataFrame({
        "feature": FEATURES,
        "coefficient": model.named_steps["classifier"].coef_[0],
    }).sort_values("coefficient", ascending=False).reset_index(drop=True)


def make_plots(target, predictions, probabilities, coefficients, output_dir):
    """Save the three figures and return them for display in the notebook."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []

    fig, ax = plt.subplots(figsize=(5.8, 4.5), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        target, predictions, labels=[0, 1], display_labels=["Outcome 0", "Outcome 1"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title("Confusion matrix - held-out test set")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    figures.append(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.5), layout="constrained")
    RocCurveDisplay.from_predictions(target, probabilities, name="Logistic regression", ax=ax)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Chance (AUC = 0.5)")
    ax.set_title("ROC curve - held-out test set")
    ax.legend(loc="lower right")
    fig.savefig(output_dir / "roc_curve.png", dpi=160)
    figures.append(fig)

    ordered = coefficients.sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    ax.barh(ordered["feature"], ordered["coefficient"],
            color=["#2563eb" if value >= 0 else "#c76b3a" for value in ordered["coefficient"]])
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Coefficient after standardizing the inputs")
    ax.set_title("Logistic regression coefficients")
    fig.savefig(output_dir / "coefficients.png", dpi=160)
    figures.append(fig)
    return figures


def predict_sample(model, values):
    if len(values) != len(FEATURES) or not np.isfinite(values).all():
        raise ValueError("Provide eight finite numeric values in the documented feature order.")
    sample = prepare_features(pd.DataFrame([values], columns=FEATURES))
    probability = float(model.predict_proba(sample)[0, 1])
    return {"outcome": int(model.predict(sample)[0]), "probability_class_1": probability}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "diabetes.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--predict", nargs=8, type=float, metavar="VALUE",
                        help="Eight measurements in FEATURES order; educational example only.")
    args = parser.parse_args()

    data = load_data(args.data)
    features = prepare_features(data)
    target = data["Outcome"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE, stratify=target,
    )
    model = build_model()
    model.fit(x_train, y_train)
    metrics, predictions, probabilities = evaluate_model(model, x_test, y_test)
    coefficients = get_coefficients(model)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {
        "dataset_rows": len(data), "training_rows": len(x_train), "test_rows": len(x_test),
        "random_state": RANDOM_STATE, "test_size": 0.2, "threshold": 0.5,
        "class_weight": "balanced", **metrics,
    }
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    coefficients.to_csv(args.output / "coefficients.csv", index=False)
    for fig in make_plots(y_test, predictions, probabilities, coefficients, args.output):
        plt.close(fig)
    print(f"Training rows: {len(x_train)} | Test rows: {len(x_test)}")
    for name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
        print(f"{name:10s}: {metrics[name]:.3f}")
    print("\n" + classification_report(y_test, predictions, digits=3, zero_division=0))
    print("Confusion matrix [rows: actual 0/1, columns: predicted 0/1]:")
    print(np.array(metrics["confusion_matrix"]))
    print(f"\nResults saved in {args.output}")
    if args.predict is not None:
        try:
            print("\nExample prediction (educational use only):")
            print(json.dumps(predict_sample(model, args.predict), indent=2))
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
