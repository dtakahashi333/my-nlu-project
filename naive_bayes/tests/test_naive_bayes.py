# naive_bayes/tests/test_naive_bayes.py

import pytest

from naive_bayes.nlu.naive_bayes import NaiveBayes


@pytest.fixture
def training_data():

    X = [
        [1, 1, 0, 0],  # hello friend
        [1, 0, 1, 0],  # hello there
        [0, 0, 1, 1],  # friend goodbye
        [0, 0, 0, 1],  # goodbye
    ]

    y = ["greeting", "greeting", "farewell", "farewell"]

    return X, y


def test_fit_identifies_classes(training_data):

    X, y = training_data

    model = NaiveBayes()
    model.fit(X, y)

    assert model.classes == ["farewell", "greeting"]


def test_fit_calculates_class_priors(training_data):

    X, y = training_data

    model = NaiveBayes()
    model.fit(X, y)

    assert model.class_priors["greeting"] == 0.5
    assert model.class_priors["farewell"] == 0.5


def test_fit_counts_features_per_class(training_data):

    X, y = training_data

    model = NaiveBayes()
    model.fit(X, y)

    assert model.feature_counts["greeting"] == [2, 1, 1, 0]
    assert model.feature_counts["farewell"] == [0, 0, 1, 2]


def test_fit_calculates_total_features_per_class(training_data):

    X, y = training_data

    model = NaiveBayes()
    model.fit(X, y)

    assert model.class_feature_totals["greeting"] == 4
    assert model.class_feature_totals["farewell"] == 3


def test_fit_returns_model_instance(training_data):

    X, y = training_data

    model = NaiveBayes()

    result = model.fit(X, y)

    assert result is model


def test_fit_raises_error_when_X_and_y_have_different_lengths():

    X = [[1, 0], [0, 1]]

    y = ["greeting"]

    model = NaiveBayes()

    with pytest.raises(ValueError):
        model.fit(X, y)


def test_fit_raises_error_when_training_data_is_empty():

    model = NaiveBayes()

    with pytest.raises(ValueError):
        model.fit([], [])


def test_fit_resets_previous_training_data():

    X, y = ([[1, 0], [0, 1]], ["greeting", "farewell"])

    model = NaiveBayes()
    model.fit(X, y)

    new_X = [[1, 1], [1, 0]]
    new_y = ["greeting", "greeting"]

    model.fit(new_X, new_y)

    assert model.classes == ["greeting"]
    assert model.class_priors == {"greeting": 1.0}
    assert model.feature_counts == {"greeting": [2, 1]}
    assert model.class_feature_totals == {"greeting": 3}


@pytest.fixture
def trained_model():

    X = [
        [1, 1, 0, 0],  # hello friend
        [1, 0, 1, 0],  # hello there
        [0, 0, 1, 1],  # friend goodbye
        [0, 0, 0, 1],  # goodbye
    ]

    y = ["greeting", "greeting", "farewell", "farewell"]

    model = NaiveBayes(alpha=1.0)
    model.fit(X, y)

    return model


def test_predict_proba_returns_one_result_per_sample(trained_model):

    X_test = [[1, 1, 0, 0], [0, 0, 1, 1]]

    probabilities = trained_model.predict_proba(X_test)

    assert len(probabilities) == 2


def test_predict_proba_returns_all_classes(trained_model):

    X_test = [[1, 1, 0, 0]]

    probabilities = trained_model.predict_proba(X_test)

    assert set(probabilities[0].keys()) == {"greeting", "farewell"}


def test_predict_proba_probabilities_sum_to_one(trained_model):

    X_test = [[1, 1, 0, 0], [0, 0, 1, 1]]

    probabilities = trained_model.predict_proba(X_test)

    for sample_probabilities in probabilities:

        assert sum(sample_probabilities.values()) == pytest.approx(1.0)


def test_predict_proba_values_are_between_zero_and_one(trained_model):

    X_test = [[1, 1, 0, 0], [0, 0, 1, 1]]

    probabilities = trained_model.predict_proba(X_test)

    for sample_probabilities in probabilities:

        for probability in sample_probabilities.values():

            assert 0.0 <= probability <= 1.0


def test_predict_proba_calculates_expected_probabilities(trained_model):

    X_test = [[1, 1, 0, 0]]

    probabilities = trained_model.predict_proba(X_test)

    # Expected probabilities calculated using
    # Multinomial Naive Bayes with Laplace smoothing.

    assert probabilities[0]["greeting"] == pytest.approx(0.821229)
    assert probabilities[0]["farewell"] == pytest.approx(0.178771)


def test_predict_proba_handles_multiple_samples(trained_model):

    X_test = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]]

    probabilities = trained_model.predict_proba(X_test)

    assert len(probabilities) == 3

    assert probabilities[0]["greeting"] > probabilities[0]["farewell"]

    assert probabilities[1]["farewell"] > probabilities[1]["greeting"]


def test_predict_proba_rejects_empty_input(trained_model):

    with pytest.raises(ValueError):
        trained_model.predict_proba([])


def test_predict_proba_rejects_incorrect_feature_dimensions(trained_model):

    X_test = [[1, 1, 0]]

    with pytest.raises(ValueError):
        trained_model.predict_proba(X_test)


def test_predict_proba_rejects_untrained_model():

    model = NaiveBayes()

    with pytest.raises(RuntimeError):
        model.predict_proba([[1, 1, 0, 0]])


def test_predict_proba_rejects_negative_features(trained_model):

    X_test = [[1, -1, 0, 0]]

    with pytest.raises(ValueError):
        trained_model.predict_proba(X_test)


def test_predict_returns_one_prediction_per_sample(trained_model):

    X_test = [
        [1, 1, 0, 0],
        [0, 0, 1, 1],
    ]

    predictions = trained_model.predict(X_test)

    assert len(predictions) == 2


def test_predict_returns_expected_classes(trained_model):

    X_test = [
        [1, 1, 0, 0],  # hello friend
        [0, 0, 1, 1],  # there goodbye
    ]

    predictions = trained_model.predict(X_test)

    assert predictions == ["greeting", "farewell"]


def test_predict_handles_multiple_samples(trained_model):

    X_test = [
        [1, 1, 0, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
    ]

    predictions = trained_model.predict(X_test)

    assert predictions == [
        "greeting",
        "farewell",
        "greeting",
        "farewell",
    ]


def test_predict_rejects_empty_input(trained_model):

    with pytest.raises(ValueError):
        trained_model.predict([])


def test_predict_rejects_untrained_model():

    model = NaiveBayes()

    X_test = [[1, 1, 0, 0]]

    with pytest.raises(RuntimeError):
        model.predict(X_test)


def test_predict_rejects_incorrect_feature_dimensions(trained_model):

    X_test = [[1, 1, 0]]

    with pytest.raises(ValueError):
        trained_model.predict(X_test)


def test_predict_rejects_negative_feature_values(trained_model):

    X_test = [[1, -1, 0, 0]]

    with pytest.raises(ValueError):
        trained_model.predict(X_test)
