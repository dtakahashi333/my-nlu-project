# naive_bayes/nlu/classifier.py

from naive_bayes.nlu.bag_of_words import BagOfWords
from naive_bayes.nlu.naive_bayes import NaiveBayes


class TextClassifier:

    def __init__(self):
        self.vectorizer = BagOfWords()
        self.classifier = NaiveBayes()
        self.trained = False

    def fit(self, sentences: list[str], labels: list[str]) -> "TextClassifier":

        self.trained = False

        samples = self.vectorizer.fit_transform(sentences)

        self.classifier.fit(samples, labels)

        self.trained = True

        return self

    def predict(self, sentences: list[str]) -> list[str]:

        if not self.trained:
            raise RuntimeError("Model must be fitted before making predictions")

        samples = self.vectorizer.transform(sentences)

        return self.classifier.predict(samples)

    def predict_proba(self, sentences: list[str]) -> list[dict[str, float]]:

        if not self.trained:
            raise RuntimeError("Model must be fitted before making predictions")

        samples = self.vectorizer.transform(sentences)

        return self.classifier.predict_proba(samples)
