from collections import defaultdict
import logging


def load_corpus(filename: str) -> list[str]:
    try:
        with open(filename, "r", encoding="utf-8") as f:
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


def get_pair_counts(vocab: dict[tuple[str, ...], int]) -> dict[tuple[str, str], int]:
    if not vocab:
        raise ValueError("Vocabulary cannot be empty")

    pairs = defaultdict(int)
    for word, freq in vocab.items():
        # Skip single-character words as they have no bigrams to extract
        if len(word) > 1:
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] += freq

    return dict(pairs)


def find_most_frequent_pair(pairs: dict[tuple[str, str], int]) -> tuple[str, str]:
    if not pairs:
        raise ValueError("Pairs dictionary cannot be empty")

    return max(pairs, key=lambda pair: (pairs[pair], pair))


def merge_pair(
    pair: tuple[str, str], vocab: dict[tuple[str, ...], int]
) -> dict[tuple[str, ...], int]:
    if not pair or len(pair) != 2:
        raise ValueError("Pair must contain exactly two characters")

    new_vocab = defaultdict(int)

    for word, freq in vocab.items():

        new_word = apply_merge(pair, word)

        new_vocab[new_word] += freq

    return dict(new_vocab)


def apply_merge(pair: tuple[str, str], word: tuple[str, ...]) -> tuple[str, ...]:
    new_word = []

    i = 0

    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            new_word.append(word[i] + word[i + 1])
            i += 2
        else:
            new_word.append(word[i])
            i += 1

    return tuple(new_word)


def train_bpe(
    filename: str, num_merges: int
) -> tuple[dict[tuple[str, ...], int], list[tuple[str, str]]]:
    if not isinstance(num_merges, int) or isinstance(num_merges, bool):
        raise TypeError("num_merges must be an integer")

    if num_merges < 0:
        raise ValueError("num_merges cannot be negative")

    merges = []

    corpus = load_corpus(filename)

    vocab = get_vocab(corpus)

    for _ in range(num_merges):

        pairs = get_pair_counts(vocab)

        if not pairs:
            break

        pair = find_most_frequent_pair(pairs)

        logging.info("Merging %s", pair)

        merges.append(pair)

        vocab = merge_pair(pair, vocab)

    return vocab, merges


def encode(text: str, merges: list[tuple[str, str]]) -> tuple[str, ...]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not isinstance(merges, list):
        raise TypeError("merges must be a list")

    for i, pair in enumerate(merges):
        if not isinstance(pair, tuple):
            raise TypeError(
                f"Each merge operation must be a tuple, "
                f"got {type(pair).__name__} at index {i}"
            )

        if len(pair) != 2:
            raise ValueError(
                f"Each merge pair must contain exactly two elements, "
                f"got {len(pair)} at index {i}"
            )

        for token in pair:
            if not isinstance(token, str):
                raise TypeError(
                    f"Each token in a merge pair must be a string, "
                    f"got {type(token).__name__} at index {i}"
                )

    tokens = tuple(text)

    for pair in merges:
        tokens = apply_merge(pair, tokens)

    return tokens


def decode(tokens: tuple[str, ...]) -> str:
    """Decode a sequence of tokens back to a string."""
    if not isinstance(tokens, tuple):
        raise TypeError("tokens must be a tuple")

    for token in tokens:
        if not isinstance(token, str):
            raise TypeError("All tokens must be strings")

    # Join all tokens together
    return "".join(tokens)
