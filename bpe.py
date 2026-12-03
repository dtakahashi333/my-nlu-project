from collections import defaultdict


def load_corpus(filename: str) -> list[str]:
    with open(filename, "r") as f:
        corpus = [line.strip() for line in f if line.strip()]

    return corpus


def get_vocab(corpus: list[str]) -> dict[tuple[str], int]:
    vocab = defaultdict(int)
    for word in corpus:
        chars: tuple[str] = tuple(word)
        vocab[chars] += 1

    return dict(vocab)


def get_pair_counts(vocab: dict[tuple[str], int]) -> dict[tuple[str, str], int]:
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq

    return dict(pairs)
