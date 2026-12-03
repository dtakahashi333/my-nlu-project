from collections import defaultdict


def load_corpus(filename):
    with open(filename, "r") as f:
        corpus = [line.strip() for line in f if line.strip()]

    return corpus


def get_vocab(corpus):
    vocab = defaultdict(int)
    for word in corpus:
        chars = tuple(word)
        vocab[chars] += 1

    return dict(vocab)


def get_pair_counts(vocab):
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq

    return dict(pairs)
