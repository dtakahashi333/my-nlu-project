# naive_bayes/tests/test_tokenizer.py

import unittest

from nlu.tokenizer import tokenize


class TestTokenizer(unittest.TestCase):

    def test_basic_tokenization(self):
        result = tokenize("book a flight to tokyo")
        expected = ["book", "a", "flight", "to", "tokyo"]
        self.assertEqual(result, expected)

    def test_lowercase_normalization(self):
        result = tokenize("BOOK A FLIGHT")
        expected = ["book", "a", "flight"]
        self.assertEqual(result, expected)

    def test_mixed_case(self):
        result = tokenize("Book A FLIGHT to Tokyo")
        expected = ["book", "a", "flight", "to", "tokyo"]
        self.assertEqual(result, expected)

    def test_punctuation(self):
        result = tokenize("Hello, world!")
        expected = ["hello", "world"]
        self.assertEqual(result, expected)

    def test_multiple_punctuation(self):
        result = tokenize("Hello!!! How are you???")
        expected = ["hello", "how", "are", "you"]
        self.assertEqual(result, expected)

    def test_multiple_whitespace(self):
        result = tokenize("book    a   flight")
        expected = ["book", "a", "flight"]
        self.assertEqual(result, expected)

    def test_leading_and_trailing_whitespace(self):
        result = tokenize("   book a flight   ")
        expected = ["book", "a", "flight"]
        self.assertEqual(result, expected)

    def test_empty_string(self):
        result = tokenize("")
        expected = []
        self.assertEqual(result, expected)

    def test_whitespace_only(self):
        result = tokenize("     ")
        expected = []
        self.assertEqual(result, expected)

    def test_numbers(self):
        result = tokenize("book flight 123")
        expected = ["book", "flight", "123"]
        self.assertEqual(result, expected)

    def test_alphanumeric_tokens(self):
        result = tokenize("flight123")
        expected = ["flight123"]
        self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
