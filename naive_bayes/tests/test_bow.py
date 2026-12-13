# naive_bayes/tests/test_bag_of_words.py

import unittest

from naive_bayes.nlu.bag_of_words import BagOfWords


class TestBagOfWords(unittest.TestCase):

    def setUp(self):
        self.sentences = ["book a flight", "find a flight", "check weather"]
        self.bow = BagOfWords()

    # -------------------------
    # FIT TESTS
    # -------------------------

    def test_fit_builds_vocabulary(self):
        self.bow.fit(self.sentences)

        expected = {"book", "a", "flight", "find", "check", "weather"}

        self.assertEqual(set(self.bow.vocabulary), expected)

    def test_fit_removes_duplicate_words(self):
        sentences = ["book book flight", "flight book"]

        self.bow.fit(sentences)

        self.assertEqual(len(self.bow.vocabulary), 2)

    def test_fit_creates_word_to_index_mapping(self):
        self.bow.fit(self.sentences)

        for word, index in self.bow.word_to_index.items():
            self.assertEqual(self.bow.vocabulary[index], word)

    def test_fit_sets_vocabulary_size(self):
        self.bow.fit(self.sentences)

        self.assertEqual(self.bow.vocabulary_size, 6)

    def test_fit_with_empty_dataset(self):
        self.bow.fit([])

        self.assertEqual(self.bow.vocabulary_size, 0)

    def test_fit_replaces_previous_vocabulary(self):
        self.bow.fit(["book flight"])
        self.bow.fit(["check weather"])

        self.assertEqual(set(self.bow.vocabulary), {"check", "weather"})

    # -------------------------
    # TRANSFORM TESTS
    # -------------------------

    def test_transform_generates_correct_vectors(self):
        self.bow.fit(self.sentences)

        result = self.bow.transform(self.sentences)

        self.assertEqual(len(result), 3)

        for vector in result:
            self.assertEqual(len(vector), 6)

    def test_transform_uses_binary_values(self):
        self.bow.fit(self.sentences)

        result = self.bow.transform(["book book flight"])

        self.assertEqual(sum(result[0]), 2)

    def test_transform_ignores_unknown_words(self):
        self.bow.fit(["book flight"])

        result = self.bow.transform(["book hotel"])

        self.assertEqual(sum(result[0]), 1)

    def test_transform_empty_sentence(self):
        self.bow.fit(["book flight"])

        result = self.bow.transform([""])

        self.assertEqual(result, [[0, 0]])

    def test_transform_empty_dataset(self):
        self.bow.fit(["book flight"])

        result = self.bow.transform([])

        self.assertEqual(result, [])

    def test_transform_preserves_vocabulary(self):
        self.bow.fit(["book flight"])

        original_vocabulary = list(self.bow.vocabulary)

        self.bow.transform(["check weather"])

        self.assertEqual(self.bow.vocabulary, original_vocabulary)

    def test_transform_without_fit(self):
        with self.assertRaises((ValueError, RuntimeError)):
            self.bow.transform(["book flight"])

    # -------------------------
    # FIT_TRANSFORM TESTS
    # -------------------------

    def test_fit_transform(self):
        result = self.bow.fit_transform(self.sentences)

        self.assertEqual(len(result), 3)

        for vector in result:
            self.assertEqual(len(vector), self.bow.vocabulary_size)

    def test_fit_transform_matches_separate_operations(self):
        bow1 = BagOfWords()
        bow2 = BagOfWords()

        result1 = bow1.fit_transform(self.sentences)

        bow2.fit(self.sentences)
        result2 = bow2.transform(self.sentences)

        self.assertEqual(result1, result2)


if __name__ == "__main__":
    unittest.main()
