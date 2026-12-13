# naive_bayes/nlu/naive_bayes.py


class NaiveBayes:

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")

        self.alpha = alpha

        self.classes = []
        self.class_priors = {}

        self.feature_counts = {}
        self.class_feature_totals = {}
        self.n_features = 0

    def fit(self, X, y):

        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")

        if len(X) == 0:
            raise ValueError("Training data cannot be empty")

        if any(value < 0 for sample in X for value in sample):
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

        # Count samples and word occureces
        for sample, class_label in zip(X, y):

            self.class_priors[class_label] += 1

            for feature_index, feature_count in enumerate(sample):

                self.feature_counts[class_label][feature_index] += feature_count

                self.class_feature_totals[class_label] += feature_count

        # Calculate class prior probabilities
        n_training_samples = len(y)

        for class_label in self.classes:
            self.class_priors[class_label] /= n_training_samples

        return self

    def predict_proba(self, X):

        if len(X) == 0:
            raise ValueError("Input data cannot be empty")

        if any(
            len(class_feature_counts) != self.n_features for class_feature_counts in X
        ):
            raise ValueError("All input vectors must have the same number of features")

        class_probabilities = {}

        for class_label in self.classes:
            class_probabilities[class_label] = [1.0] * len(X)

        for sample_index, sample in enumerate(X):

            for class_label in self.classes:

                class_feature_counts = self.feature_counts[class_label]

                for feature_index, feature_count in enumerate(class_feature_counts):

                    sample_feature_count = sample[feature_index]

                    class_probabilities[class_label][sample_index] *= (
                        (feature_count + self.alpha)
                        / (
                            self.class_feature_totals[class_label]
                            + self.alpha * self.n_features
                        )
                    ) ** sample_feature_count

                class_probabilities[class_label][sample_index] *= self.class_priors[
                    class_label
                ]

        for sample_index in range(len(X)):

            total_score = 0

            for class_label in class_probabilities:
                total_score += class_probabilities[class_label][sample_index]

            for class_label in class_probabilities:
                class_probabilities[class_label][sample_index] = (
                    class_probabilities[class_label][sample_index] / total_score
                )

        return class_probabilities

    def predict(self, X):
        pass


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

    # P(hello | greeting)
    probabilities = model.predict_proba(X)


if __name__ == "__main__":
    main()
