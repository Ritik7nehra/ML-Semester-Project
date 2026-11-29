import unittest
from unittest import mock

import numpy as np
from sklearn.neighbors import NearestCentroid

from ml_semester_project.experiment_runner import (
    EXPERIMENT_PLAN,
    MODEL_RUNNERS,
    ExperimentConfig,
    run_experiment,
)
from ml_semester_project.features import (
    REFERENCE_FEATURES,
    UNIGRAM_BIGRAM_FEATURES,
    build_vectorizer,
)
from ml_semester_project.models.nearest_centroid import (
    SparseNearestCentroid,
    run_model,
)

from synthetic import make_reviews


class SparseNearestCentroidTest(unittest.TestCase):
    def setUp(self):
        self.training = make_reviews(120, seed=1)
        self.evaluation = make_reviews(60, seed=2)
        vectorizer = build_vectorizer(REFERENCE_FEATURES)
        self.x_train = vectorizer.fit_transform(self.training["text"])
        self.x_eval = vectorizer.transform(self.evaluation["text"])

    def test_predictions_match_scikit_learn_on_dense_input(self):
        ours = SparseNearestCentroid().fit(self.x_train, self.training["label"])
        reference = NearestCentroid().fit(
            self.x_train.toarray(), self.training["label"]
        )
        np.testing.assert_array_equal(
            ours.predict(self.x_eval), reference.predict(self.x_eval.toarray())
        )

    def test_centroids_are_the_class_means(self):
        model = SparseNearestCentroid().fit(self.x_train, self.training["label"])
        labels = self.training["label"].to_numpy()
        for row, label in enumerate(model.classes_):
            expected = np.asarray(self.x_train[labels == label].mean(axis=0)).ravel()
            np.testing.assert_allclose(model.centroids_[row], expected)

    def test_input_stays_sparse(self):
        # Fitting and predicting must never densify: the real TF-IDF matrix has
        # about 20,000 rows x 50,000 columns, which would need 8 GB as an array.
        def refuse(*args, **kwargs):
            raise AssertionError("the sparse matrix was densified")

        matrix_type = type(self.x_train)
        with mock.patch.object(matrix_type, "toarray", refuse), mock.patch.object(
            matrix_type, "todense", refuse
        ):
            model = SparseNearestCentroid().fit(self.x_train, self.training["label"])
            predictions = model.predict(self.x_eval)
        self.assertEqual(len(predictions), len(self.evaluation))

    def test_the_densify_guard_really_trips(self):
        def refuse(*args, **kwargs):
            raise AssertionError("the sparse matrix was densified")

        with mock.patch.object(type(self.x_train), "toarray", refuse):
            with self.assertRaises(AssertionError):
                self.x_train.toarray()


class NearestCentroidRunnerTest(unittest.TestCase):
    def setUp(self):
        self.training = make_reviews(120, seed=1)
        self.evaluation = make_reviews(60, seed=2)

    def test_it_learns_the_synthetic_task_and_ignores_the_seed(self):
        first = run_model(self.training, self.evaluation, seed=1)
        second = run_model(self.training, self.evaluation, seed=999)
        np.testing.assert_array_equal(first, second)
        self.assertGreater((first == self.evaluation["label"].to_numpy()).mean(), 0.95)

    def test_it_accepts_the_feature_settings_of_the_ablation(self):
        predictions = run_model(
            self.training, self.evaluation, seed=0, features=UNIGRAM_BIGRAM_FEATURES
        )
        self.assertEqual(len(predictions), len(self.evaluation))

    def test_it_runs_through_the_harness(self):
        self.assertIn("nearest_centroid", MODEL_RUNNERS)
        metrics, predictions = run_experiment(
            ExperimentConfig("nearest_centroid", 0.5, EXPERIMENT_PLAN.repeat_seeds[0]),
            EXPERIMENT_PLAN,
            self.training,
            self.evaluation,
            evaluation_set="validation",
            split_seed=EXPERIMENT_PLAN.split_seed,
            features=UNIGRAM_BIGRAM_FEATURES,
        )
        self.assertEqual(metrics["status"], "completed")
        self.assertEqual(metrics["training_rows"], 60)
        self.assertGreater(metrics["accuracy"], 0.9)
        self.assertEqual(len(predictions), len(self.evaluation))


if __name__ == "__main__":
    unittest.main()
