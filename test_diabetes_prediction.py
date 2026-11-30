"""Small checks for missing-value handling, data leakage, and evaluation."""

import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from diabetes_prediction import (
    FEATURES, RANDOM_STATE, ZERO_AS_MISSING, build_model, evaluate_model,
    load_data, predict_sample, prepare_features,
)


class DiabetesProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        features = prepare_features(cls.data)
        cls.x_train, cls.x_test, cls.y_train, cls.y_test = train_test_split(
            features, cls.data["Outcome"], test_size=0.2,
            random_state=RANDOM_STATE, stratify=cls.data["Outcome"],
        )
        cls.model = build_model().fit(cls.x_train, cls.y_train)

    def test_zero_measurements_are_missing_but_zero_pregnancies_remain(self):
        row = pd.DataFrame([[0, 0, 0, 0, 0, 0, 0.3, 35]], columns=FEATURES)
        cleaned = prepare_features(row)
        self.assertTrue(cleaned[ZERO_AS_MISSING].isna().all().all())
        self.assertEqual(cleaned.loc[0, "Pregnancies"], 0)
        self.assertEqual(row.loc[0, "Glucose"], 0)

    def test_preprocessing_learns_only_from_training_rows(self):
        self.assertTrue(self.x_train.index.intersection(self.x_test.index).empty)
        np.testing.assert_allclose(
            self.model.named_steps["imputer"].statistics_,
            self.x_train.median().to_numpy(),
        )
        self.assertEqual(self.model.named_steps["scaler"].n_samples_seen_, len(self.x_train))

    def test_evaluation_covers_the_test_set(self):
        metrics, predictions, probabilities = evaluate_model(self.model, self.x_test, self.y_test)
        self.assertEqual(np.sum(metrics["confusion_matrix"]), len(self.y_test))
        self.assertEqual(len(predictions), len(self.y_test))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_prediction_accepts_a_valid_row_and_rejects_bad_inputs(self):
        values = [2, 120, 70, 20, 80, 28, 0.4, 35]
        result = predict_sample(self.model, values)
        self.assertIn(result["outcome"], [0, 1])
        self.assertGreaterEqual(result["probability_class_1"], 0)
        self.assertLessEqual(result["probability_class_1"], 1)
        for bad_values in [values[:-1], [-1] + values[1:], [np.inf] + values[1:]]:
            with self.assertRaises(ValueError):
                predict_sample(self.model, bad_values)


if __name__ == "__main__":
    unittest.main()
