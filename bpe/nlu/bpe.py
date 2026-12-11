# bpe/nlu/bpe.py

from collections import defaultdict
import logging


def load_corpus(filename: str) -> list[str]:
    """Load a corpus from a text file.

    Args:
        filename: Path to the corpus text file

    Returns:
        List of words (lines) from the corpus file

    Raises:
        FileNotFoundError: If the file doesn't exist
        PermissionError: If no permission to read the file
        ValueError: If the file is empty or contains only whitespace
    """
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
    """Build vocabulary from a corpus of words.

    Args:
        corpus: List of words (strings) to build vocabulary from

    Returns:
        Dictionary mapping character tuples to their frequencies

    Raises:
        ValueError: If the corpus is empty
    """
    if not corpus:
        raise ValueError("Corpus cannot be empty")

    vocab = defaultdict(int)
    for word in corpus:
        chars: tuple[str, ...] = tuple(word)
        # Skip empty words
        if len(chars) > 0:
            vocab[chars] += 1

    return dict(vocab)


def get_pair_counts(vocab: dict[tuple[str, ...], int]) -> dict[tuple[str, str], int]:
    """Extract bigram counts from vocabulary.

    Args:
        vocab: Vocabulary dictionary mapping character tuples to frequencies

    Returns:
        Dictionary mapping character pairs (bigrams) to their combined frequencies

    Raises:
        ValueError: If the vocabulary is empty
    """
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
    """Find the most frequent character pair for merging.

    Args:
        pairs: Dictionary mapping character pairs to their frequencies

    Returns:
        The character pair with the highest frequency (ties broken alphabetically)

    Raises:
        ValueError: If the pairs dictionary is empty
    """
    if not pairs:
        raise ValueError("Pairs dictionary cannot be empty")

    return max(pairs, key=lambda pair: (pairs[pair], pair))


def merge_pair(
    pair: tuple[str, str], vocab: dict[tuple[str, ...], int]
) -> dict[tuple[str, ...], int]:
    """Apply a merge operation across the vocabulary.

    Args:
        pair: The character pair to merge (tuple of two characters)
        vocab: Current vocabulary dictionary

    Returns:
        New vocabulary dictionary with merged tokens

    Raises:
        ValueError: If the pair doesn't contain exactly two characters
    """
    if not pair or len(pair) != 2:
        raise ValueError("Pair must contain exactly two characters")

    new_vocab = defaultdict(int)

    for word, freq in vocab.items():

        new_word = apply_merge(pair, word)

        new_vocab[new_word] += freq

    return dict(new_vocab)


def apply_merge(pair: tuple[str, str], word: tuple[str, ...]) -> tuple[str, ...]:
    """Apply a merge operation to a single word.

    Args:
        pair: The character pair to merge (tuple of two characters)
        word: Word represented as a tuple of characters

    Returns:
        Word with the specified pair merged into a single token
    """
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
    """Train a Byte Pair Encoding (BPE) model from a corpus.

    Args:
        filename: Path to the corpus text file
        num_merges: Number of merge operations to perform

    Returns:
        Tuple of (final vocabulary, list of merge operations performed)

    Raises:
        TypeError: If num_merges is not an integer or is a boolean
        ValueError: If num_merges is negative
    """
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
    """Encode text using learned BPE merge operations.

    Args:
        text: Text string to encode
        merges: List of merge operations (tuples of character pairs) in training order

    Returns:
        Tuple of tokens representing the encoded text

    Raises:
        TypeError: If text is not a string or merges is not a list
        ValueError: If any merge pair doesn't contain exactly two elements
        TypeError: If any element in a merge pair is not a string
    """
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
    """Decode a sequence of tokens back to a string.

    Args:
        tokens: Tuple of token strings to decode

    Returns:
        Reconstructed string from the tokens

    Raises:
        TypeError: If tokens is not a tuple or contains non-string elements
    """
    if not isinstance(tokens, tuple):
        raise TypeError("tokens must be a tuple")

    for token in tokens:
        if not isinstance(token, str):
            raise TypeError("All tokens must be strings")

    # Join all tokens together
    return "".join(tokens)
