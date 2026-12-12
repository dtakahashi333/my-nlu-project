# naive_bayes/nlu/bag_of_words.py

from naive_bayes.nlu.tokenizer import tokenize


class BagOfWords:

    def __init__(self, binary=False):
        self.vocabulary = []
        self.vocabulary_size = 0
        self.word_to_index = {}
        self.binary = binary

    def fit(self, sentences: list[str]):

        # Reset word_to_index
        self.word_to_index = {}

        tokens = set()

        for sentence in sentences:
            tokens |= set(tokenize(sentence))

        self.vocabulary = list(tokens)

        # Sort the vocabulary alphabetically
        self.vocabulary.sort()

        self.vocabulary_size = len(self.vocabulary)

        for i in range(len(self.vocabulary)):
            self.word_to_index[self.vocabulary[i]] = i

    def transform(self, sentences: list[str]) -> list[list[int]]:

        if len(self.vocabulary) == 0:
            raise ValueError

        vectors = []

        for sentence in sentences:
            tokens = tokenize(sentence)

            vector = [0] * self.vocabulary_size

            for token in tokens:
                if token in self.word_to_index:

                    index = self.word_to_index[token]

                    if self.binary:
                        vector[index] = 1
                    else:
                        vector[index] += 1

            vectors.append(vector)

        return vectors

    def fit_transform(self, sentences: list[str]) -> list[list[int]]:

        self.fit(sentences)

        return self.transform(sentences)
