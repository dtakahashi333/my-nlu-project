# naive_bayes/nlu/naive_bayes.py


class NaiveBayes:

    def __init__(self, alpha: float = 1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")

        self.alpha = alpha

        self.classes = []
        self.class_priors = {}

        self.feature_counts = {}
        self.class_feature_totals = {}
        self.n_features = 0

        self.trained = False

    def fit(self, X: list[list[int]], y: list[str]) -> "NaiveBayes":

        self.trained = False

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")

        if len(X) == 0:
            raise ValueError("Training data cannot be empty")

        if any(len(sample) == 0 for sample in X):
            raise ValueError("Sample data cannot be empty")

        if any(feature_count < 0 for sample in X for feature_count in sample):
            raise ValueError("Feature values must be non-negative")

        self.classes = sorted(set(y))

        self.n_features = len(X[0])

        if any(len(sample) != self.n_features for sample in X):
            raise ValueError("All samples must have the same number of features")

        # Initialize counters
        self.class_priors = {}
        self.feature_counts = {}
        self.class_feature_totals = {}

        for class_label in self.classes:
            self.class_priors[class_label] = 0
            self.feature_counts[class_label] = [0] * self.n_features
            self.class_feature_totals[class_label] = 0

        # Count samples and word occurrences
        for sample, class_label in zip(X, y):

            self.class_priors[class_label] += 1

            for feature_index, feature_count in enumerate(sample):

                self.feature_counts[class_label][feature_index] += feature_count

                self.class_feature_totals[class_label] += feature_count

        # Calculate class prior probabilities
        n_training_samples = len(y)

        for class_label in self.classes:
            self.class_priors[class_label] /= n_training_samples

        self.trained = True

        return self

    def predict_proba(self, X: list[list[int]]) -> list[dict[str, float]]:

        if not self.trained:
            raise RuntimeError("Model must be fitted before making predictions")

        if len(X) == 0:
            raise ValueError("Input data cannot be empty")

        if any(len(sample) != self.n_features for sample in X):
            raise ValueError("All input vectors must have the same number of features")

        if any(feature_count < 0 for sample in X for feature_count in sample):
            raise ValueError("Feature values must be non-negative")

        sample_probabilities = [{} for _ in range(len(X))]

        for sample_index, sample in enumerate(X):

            for class_label in self.classes:

                sample_probabilities[sample_index][class_label] = 1.0

                class_feature_counts = self.feature_counts[class_label]

                for feature_index, feature_count in enumerate(class_feature_counts):

                    sample_feature_count = sample[feature_index]

                    sample_probabilities[sample_index][class_label] *= (
                        (feature_count + self.alpha)
                        / (
                            self.class_feature_totals[class_label]
                            + self.alpha * self.n_features
                        )
                    ) ** sample_feature_count

                sample_probabilities[sample_index][class_label] *= self.class_priors[
                    class_label
                ]

        for sample_index, sample_class_probabilities in enumerate(sample_probabilities):

            total_score = sum(sample_class_probabilities.values())

            for class_label in sample_class_probabilities:

                sample_probabilities[sample_index][class_label] /= total_score

        return sample_probabilities

    def predict(self, X: list[list[int]]) -> list[str]:

        sample_probabilities = self.predict_proba(X)

        predictions = [[] for _ in range(len(X))]

        for sample_index, probabilities in enumerate(sample_probabilities):
            predictions[sample_index] = max(
                probabilities,
                key=lambda class_label: (
                    probabilities[class_label],
                    class_label,
                ),
            )

        return predictions


"""
X = [
    [1, 1, 0, 0],  # hello friend
    [1, 0, 1, 0],  # hello there
    [0, 0, 1, 1],  # friend goodbye
    [0, 0, 0, 1]   # goodbye
]

y = [
    "greeting",
    "greeting",
    "farewell",
    "farewell"
]
"""


def main():
    X = [
        [1, 1, 0, 0],  # hello friend
        [1, 0, 1, 0],  # hello there
        [0, 0, 1, 1],  # friend goodbye
        [0, 0, 0, 1],  # goodbye
    ]

    y = ["greeting", "greeting", "farewell", "farewell"]

    model = NaiveBayes()
    model.fit(X, y)

    # Calculate class probabilities for training samples
    results = model.predict(X)


if __name__ == "__main__":
    main()
