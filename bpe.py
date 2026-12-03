from collections import defaultdict


def load_corpus(filename: str) -> list[str]:
    try:
        with open(filename, "r") as f:
            corpus = [line.strip() for line in f if line.strip()]

        if not corpus:
            raise ValueError(
                f"Corpus file '{filename}' is empty or contains no valid lines"
            )

    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Cannot find corpus file: {filename}") from exc
    except PermissionError as exc:
        raise PermissionError(f"No permission to read corpus file: {filename}") from exc

    return corpus


def get_vocab(corpus: list[str]) -> dict[tuple[str, ...], int]:
    if not corpus:
        raise ValueError("Corpus cannot be empty")

    vocab = defaultdict(int)
    for word in corpus:
        chars: tuple[str] = tuple(word)
        # Skip empty words
        if len(chars) > 0:
            vocab[chars] += 1

    return dict(vocab)


def get_pair_counts(vocab: dict[tuple[str], int]) -> dict[tuple[str, str], int]:
    if not vocab:
        raise ValueError("Vocabulary cannot be empty")

    pairs = defaultdict(int)
    for word, freq in vocab.items():
        # Skip single-character words as they have no bigrams to extract
        if len(word) > 1:
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq

    return dict(pairs)
