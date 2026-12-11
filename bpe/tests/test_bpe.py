# bpe/nlu/test_bpe.py

import pytest

from bpe.nlu.bpe import (
    decode,
    encode,
    load_corpus,
    get_vocab,
    get_pair_counts,
    find_most_frequent_pair,
    apply_merge,
    merge_pair,
    train_bpe,
)


class TestLoadCorpus:
    def test_load_valid_file(self, tmp_path):
        """Test loading a valid corpus file."""
        file = tmp_path / "corpus.txt"
        file.write_text("hello\nworld\ntest")

        result = load_corpus(str(file))

        assert len(result) == 3
        assert result == ["hello", "world", "test"]

    def test_load_empty_file(self, tmp_path):
        """Test loading an empty file."""
        file = tmp_path / "empty.txt"
        file.write_text("")

        with pytest.raises(ValueError, match="Corpus file.*is empty"):
            load_corpus(str(file))

    def test_load_whitespace_only_file(self, tmp_path):
        """Test loading a file containing only whitespace."""
        file = tmp_path / "whitespace.txt"
        file.write_text("  \n\t\n   ")

        with pytest.raises(ValueError, match="Corpus file.*is empty"):
            load_corpus(str(file))

    def test_load_missing_file(self):
        """Test loading a non-existent file."""
        with pytest.raises(
            FileNotFoundError,
            match="Cannot find corpus file: nonexistent.txt",
        ):
            load_corpus("nonexistent.txt")

    def test_load_single_line(self, tmp_path):
        """Test loading a single-line file."""
        file = tmp_path / "single.txt"
        file.write_text("only one word\n")

        result = load_corpus(str(file))

        assert result == ["only one word"]

    def test_load_skips_empty_lines(self, tmp_path):
        """Test that empty lines are ignored."""
        file = tmp_path / "corpus.txt"
        file.write_text("hello\n\nworld\n\n")

        result = load_corpus(str(file))

        assert result == ["hello", "world"]


class TestGetVocab:
    def test_get_vocab_normal(self):
        """Test building vocabulary from a normal corpus."""
        corpus = ["hello", "world", "hello"]

        vocab = get_vocab(corpus)

        assert vocab == {
            ("h", "e", "l", "l", "o"): 2,
            ("w", "o", "r", "l", "d"): 1,
        }

    def test_get_vocab_empty_corpus(self):
        """Test building vocabulary from an empty corpus."""
        with pytest.raises(ValueError, match="Corpus cannot be empty"):
            get_vocab([])

    def test_get_vocab_single_char_words(self):
        """Test handling single-character words."""
        corpus = ["a", "b", "c"]

        vocab = get_vocab(corpus)

        assert vocab == {
            ("a",): 1,
            ("b",): 1,
            ("c",): 1,
        }

    def test_get_vocab_repeated_words(self):
        """Test frequency aggregation of repeated words."""
        corpus = ["hello", "hello", "hello", "world"]

        vocab = get_vocab(corpus)

        assert vocab[("h", "e", "l", "l", "o")] == 3
        assert vocab[("w", "o", "r", "l", "d")] == 1


class TestGetPairCounts:
    def test_get_pair_counts_normal(self):
        """Test extracting bigram counts."""
        vocab = {
            ("h", "e", "l", "l", "o"): 1,
            ("w", "o", "r", "l", "d"): 1,
        }

        pairs = get_pair_counts(vocab)

        assert pairs == {
            ("h", "e"): 1,
            ("e", "l"): 1,
            ("l", "l"): 1,
            ("l", "o"): 1,
            ("w", "o"): 1,
            ("o", "r"): 1,
            ("r", "l"): 1,
            ("l", "d"): 1,
        }

    def test_get_pair_counts_empty_vocab(self):
        """Test extracting pairs from an empty vocabulary."""
        with pytest.raises(ValueError, match="Vocabulary cannot be empty"):
            get_pair_counts({})

    def test_get_pair_counts_single_char_words_only(self):
        """Test vocabulary containing only single-character words."""
        vocab = {
            ("a",): 1,
            ("b",): 1,
        }

        pairs = get_pair_counts(vocab)

        assert pairs == {}

    def test_get_pair_counts_repeated_words(self):
        """Test weighted pair counts for repeated words."""
        vocab = {
            ("h", "e", "l", "l", "o"): 2,
        }

        pairs = get_pair_counts(vocab)

        assert pairs == {
            ("h", "e"): 2,
            ("e", "l"): 2,
            ("l", "l"): 2,
            ("l", "o"): 2,
        }

    def test_get_pair_counts_frequency_aggregation(self):
        """Test pair frequencies across different vocabulary entries."""
        vocab = {
            ("a", "b", "c"): 2,
            ("a", "b"): 3,
        }

        pairs = get_pair_counts(vocab)

        assert pairs[("a", "b")] == 5
        assert pairs[("b", "c")] == 2

    def test_get_pair_counts_overlapping_pairs(self):
        """Test counting overlapping adjacent pairs."""
        vocab = {
            ("a", "a", "a"): 2,
        }

        pairs = get_pair_counts(vocab)

        assert pairs == {
            ("a", "a"): 4,
        }


class TestFindMostFrequentPair:
    def test_find_most_frequent_pair(self):
        """Test identifying the most frequent pair."""
        pairs = {
            ("a", "b"): 3,
            ("b", "c"): 5,
            ("c", "d"): 2,
        }

        result = find_most_frequent_pair(pairs)

        assert result == ("b", "c")

    def test_find_most_frequent_pair_empty(self):
        """Test handling an empty pairs dictionary."""
        with pytest.raises(ValueError, match="Pairs dictionary cannot be empty"):
            find_most_frequent_pair({})

    def test_find_most_frequent_pair_single_entry(self):
        """Test finding the most frequent pair with one entry."""
        pairs = {
            ("a", "b"): 10,
        }

        assert find_most_frequent_pair(pairs) == ("a", "b")


class TestApplyMerge:
    def test_apply_merge_normal(self):
        """Test merging adjacent characters."""
        word = ("a", "b", "c", "d")
        pair = ("b", "c")

        result = apply_merge(pair, word)

        assert result == ("a", "bc", "d")

    def test_apply_merge_multiple_occurrences(self):
        """Test merging multiple non-overlapping occurrences."""
        word = ("a", "b", "a", "b")
        pair = ("a", "b")

        result = apply_merge(pair, word)

        assert result == ("ab", "ab")

    def test_apply_merge_overlapping_occurrences(self):
        """Test left-to-right merging of overlapping pairs."""
        word = ("a", "a", "a")
        pair = ("a", "a")

        result = apply_merge(pair, word)

        assert result == ("aa", "a")

    def test_apply_merge_no_matching_pair(self):
        """Test merging when the pair does not exist."""
        word = ("a", "b", "c")
        pair = ("x", "y")

        result = apply_merge(pair, word)

        assert result == word

    def test_apply_merge_single_character(self):
        """Test merging a single-character word."""
        word = ("a",)
        pair = ("a", "b")

        result = apply_merge(pair, word)

        assert result == ("a",)

    def test_apply_merge_empty_word(self):
        """Test merging an empty word."""
        word = ()
        pair = ("a", "b")

        result = apply_merge(pair, word)

        assert result == ()


class TestMergePair:
    def test_merge_pair_normal(self):
        """Test merging a pair across the vocabulary."""
        vocab = {
            ("a", "b", "c"): 2,
            ("a", "b", "d"): 1,
        }

        result = merge_pair(("a", "b"), vocab)

        assert result == {
            ("ab", "c"): 2,
            ("ab", "d"): 1,
        }

    def test_merge_pair_frequency_aggregation(self):
        """Test aggregating frequencies after merging."""
        vocab = {
            ("a", "b", "c"): 2,
            ("ab", "c"): 3,
        }

        result = merge_pair(("a", "b"), vocab)

        assert result == {
            ("ab", "c"): 5,
        }

    def test_merge_pair_no_matching_pair(self):
        """Test merging when no vocabulary entry contains the pair."""
        vocab = {
            ("a", "b"): 2,
            ("c", "d"): 1,
        }

        result = merge_pair(("x", "y"), vocab)

        assert result == vocab

    def test_merge_pair_invalid_pair(self):
        """Test rejection of an invalid pair."""
        vocab = {
            ("a", "b"): 1,
        }

        with pytest.raises(ValueError, match="Pair must contain exactly two"):
            merge_pair(("a",), vocab)


class TestTrainBPE:
    def test_train_bpe_normal(self, tmp_path):
        """Test training BPE with a normal corpus."""
        file = tmp_path / "corpus.txt"
        file.write_text("abab\nabab")

        vocab, merges = train_bpe(str(file), 1)

        assert merges == [("a", "b")]
        assert vocab == {
            ("ab", "ab"): 2,
        }

    def test_train_bpe_multiple_merges(self, tmp_path):
        """Test performing multiple BPE merges."""
        file = tmp_path / "corpus.txt"
        file.write_text("abab\nabab")

        vocab, merges = train_bpe(str(file), 2)

        assert len(merges) == 2
        assert merges[0] == ("a", "b")
        assert merges[1] == ("ab", "ab")
        assert vocab == {
            ("abab",): 2,
        }

    def test_train_bpe_zero_merges(self, tmp_path):
        """Test training with zero requested merges."""
        file = tmp_path / "corpus.txt"
        file.write_text("hello\nworld")

        original_vocab = get_vocab(load_corpus(str(file)))

        vocab, merges = train_bpe(str(file), 0)

        assert vocab == original_vocab
        assert merges == []

    def test_train_bpe_stops_when_no_pairs(self, tmp_path):
        """Test stopping when vocabulary contains no pairs."""
        file = tmp_path / "corpus.txt"
        file.write_text("a\nb\nc")

        vocab, merges = train_bpe(str(file), 10)

        assert vocab == {
            ("a",): 1,
            ("b",): 1,
            ("c",): 1,
        }
        assert merges == []

    def test_train_bpe_negative_merges(self):
        """Test rejecting negative merge counts."""
        with pytest.raises(ValueError, match="num_merges cannot be negative"):
            train_bpe("corpus.txt", -1)

    def test_train_bpe_float_merges(self):
        """Test rejecting floating-point merge counts."""
        with pytest.raises(TypeError, match="num_merges must be an integer"):
            train_bpe("corpus.txt", 1.5)

    def test_train_bpe_boolean_merges(self):
        """Test rejecting boolean merge counts."""
        with pytest.raises(TypeError, match="num_merges must be an integer"):
            train_bpe("corpus.txt", True)


class TestIntegration:
    def test_full_pipeline(self, tmp_path):
        """Test the complete BPE training pipeline."""
        file = tmp_path / "test.txt"
        file.write_text("low\nlowest\nnewest\nwider\nnew\nlow\nlow")

        corpus = load_corpus(str(file))
        vocab = get_vocab(corpus)
        pairs = get_pair_counts(vocab)

        assert len(corpus) == 7
        assert vocab[("l", "o", "w")] == 3
        assert ("l", "o") in pairs

    def test_full_training_pipeline(self, tmp_path):
        """Test loading, vocabulary creation, and BPE training."""
        file = tmp_path / "test.txt"
        file.write_text("abab\nabab\nabab")

        corpus = load_corpus(str(file))
        initial_vocab = get_vocab(corpus)

        assert initial_vocab == {
            ("a", "b", "a", "b"): 3,
        }

        vocab, merges = train_bpe(str(file), 2)

        assert merges == [
            ("a", "b"),
            ("ab", "ab"),
        ]

        assert vocab == {
            ("abab",): 3,
        }


class TestEncode:
    def test_encode_normal(self):
        """Test encoding text using learned merges."""
        merges = [
            ("a", "b"),
            ("ab", "c"),
        ]

        result = encode("abc", merges)

        assert result == ("abc",)

    def test_encode_multiple_tokens(self):
        """Test encoding text with partially matching merges."""
        merges = [
            ("a", "b"),
            ("ab", "c"),
        ]

        result = encode("abcd", merges)

        assert result == ("abc", "d")

    def test_encode_no_merges(self):
        """Test encoding without any learned merges."""
        result = encode("hello", [])

        assert result == ("h", "e", "l", "l", "o")

    def test_encode_empty_text(self):
        """Test encoding an empty string."""
        result = encode("", [])

        assert result == ()

    def test_encode_single_character(self):
        """Test encoding a single character."""
        result = encode("a", [("a", "b")])

        assert result == ("a",)

    def test_encode_repeated_characters(self):
        """Test encoding repeated characters."""
        merges = [
            ("a", "a"),
        ]

        result = encode("aaaa", merges)

        assert result == ("aa", "aa")

    def test_encode_overlapping_pairs(self):
        """Test encoding overlapping character pairs."""
        merges = [
            ("a", "a"),
        ]

        result = encode("aaa", merges)

        assert result == ("aa", "a")

    def test_encode_merge_order(self):
        """Test that merges are applied in training order."""
        merges = [
            ("a", "b"),
            ("ab", "c"),
            ("abc", "d"),
        ]

        result = encode("abcd", merges)

        assert result == ("abcd",)

    def test_encode_invalid_text(self):
        """Test rejecting non-string input."""
        with pytest.raises(TypeError, match="text must be a string"):
            encode(123, [])

    def test_encode_invalid_merges(self):
        """Test rejecting non-list merge input."""
        with pytest.raises(TypeError, match="merges must be a list"):
            encode("hello", None)

    def test_encode_invalid_merge_pair(self):
        """Test rejecting malformed merge pairs."""
        with pytest.raises(
            ValueError,
            match="Each merge pair must contain exactly two elements",
        ):
            encode("hello", [("h",)])

    def test_encode_merge_pair_wrong_type(self):
        """Test rejecting merge operations that are not tuples."""
        with pytest.raises(
            TypeError,
            match="Each merge operation must be a tuple",
        ):
            encode("hello", [["h", "e"]])

    def test_encode_invalid_merge_elements(self):
        """Test rejecting non-string merge elements."""
        with pytest.raises(
            TypeError,
            match="Each token in a merge pair must be a string",
        ):
            encode("hello", [("h", 1)])


class TestDecode:
    def test_decode_normal(self):
        tokens = ("he", "llo")

        assert decode(tokens) == "hello"

    def test_decode_single_token(self):
        tokens = ("hello",)

        assert decode(tokens) == "hello"

    def test_decode_empty_tokens(self):
        tokens = ()

        assert decode(tokens) == ""

    def test_decode_invalid_input(self):
        with pytest.raises(TypeError, match="tokens must be a tuple"):
            decode(["he", "llo"])

    def test_decode_invalid_token_elements(self):
        with pytest.raises(TypeError, match="All tokens must be strings"):
            decode(("hello", 123))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
