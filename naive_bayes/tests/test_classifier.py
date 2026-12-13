# naive_bayes/tests/test_classifier.py

import pytest

from naive_bayes.nlu.classifier import TextClassifier


@pytest.fixture
def classifier():
    model = TextClassifier()

    model.fit(
        [
            "good good",
            "good nice",
            "bad bad",
            "bad awful",
        ],
        [
            "positive",
            "positive",
            "negative",
            "negative",
        ],
    )

    return model


class TestTextClassifier:

    def test_fit_returns_self(self):
        model = TextClassifier()

        result = model.fit(
            ["good", "bad"],
            ["positive", "negative"],
        )

        assert result is model

    def test_fit_builds_vocabulary(self):
        model = TextClassifier()

        model.fit(
            ["hello friend", "goodbye friend"],
            ["greeting", "farewell"],
        )

        assert model.vectorizer.vocabulary == [
            "friend",
            "goodbye",
            "hello",
        ]

    def test_predict_returns_correct_classes(self, classifier):
        predictions = classifier.predict(
            [
                "good",
                "bad",
            ]
        )

        assert predictions == [
            "positive",
            "negative",
        ]

    def test_predict_returns_one_label_per_sentence(self, classifier):
        sentences = [
            "good",
            "bad",
            "good nice",
        ]

        predictions = classifier.predict(sentences)

        assert len(predictions) == len(sentences)

    def test_predict_proba_returns_valid_probabilities(self, classifier):
        probabilities = classifier.predict_proba(
            [
                "good",
                "bad",
            ]
        )

        assert len(probabilities) == 2

        for sample_probabilities in probabilities:
            assert set(sample_probabilities.keys()) == {
                "positive",
                "negative",
            }

            assert all(
                0.0 <= probability <= 1.0
                for probability in sample_probabilities.values()
            )

            assert sum(sample_probabilities.values()) == pytest.approx(1.0)

    def test_predict_proba_assigns_higher_probability_to_correct_class(
        self, classifier
    ):
        probabilities = classifier.predict_proba(
            [
                "good",
                "bad",
            ]
        )

        assert probabilities[0]["positive"] > probabilities[0]["negative"]

        assert probabilities[1]["negative"] > probabilities[1]["positive"]

    def test_predict_handles_unseen_words(self, classifier):
        predictions = classifier.predict(
            [
                "unknownword",
            ]
        )

        assert predictions == ["positive"]

    def test_predict_proba_handles_unseen_words(self, classifier):
        probabilities = classifier.predict_proba(
            [
                "unknownword",
            ]
        )

        assert sum(probabilities[0].values()) == pytest.approx(1.0)

    def test_unseen_words_do_not_change_vocabulary(self, classifier):
        original_vocabulary = classifier.vectorizer.vocabulary.copy()

        classifier.predict(
            [
                "completely unknown words",
            ]
        )

        assert classifier.vectorizer.vocabulary == original_vocabulary

    def test_empty_sentence_uses_class_priors(self, classifier):
        probabilities = classifier.predict_proba([""])

        assert probabilities[0]["positive"] == pytest.approx(0.5)
        assert probabilities[0]["negative"] == pytest.approx(0.5)

    def test_fit_raises_error_for_mismatched_inputs(self):
        model = TextClassifier()

        with pytest.raises(ValueError):
            model.fit(
                ["good", "bad"],
                ["positive"],
            )

    def test_predict_raises_error_before_training(self):
        model = TextClassifier()

        with pytest.raises(RuntimeError):
            model.predict(["good"])

    def test_predict_proba_raises_error_before_training(self):
        model = TextClassifier()

        with pytest.raises(RuntimeError):
            model.predict_proba(["good"])

    def test_predict_raises_error_for_empty_input(self, classifier):
        with pytest.raises(ValueError):
            classifier.predict([])

    def test_predict_proba_raises_error_for_empty_input(self, classifier):
        with pytest.raises(ValueError):
            classifier.predict_proba([])
