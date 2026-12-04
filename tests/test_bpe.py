import pytest

import os

# Import from parent directory to maintain same import paths after moving
from src.bpe import load_corpus, get_vocab, get_pair_counts  # type: ignore[no-redef]


class TestLoadCorpus:
    def test_load_valid_file(self, tmp_path):
        """Test loading a valid corpus file"""
        (tmp_path / "corpus.txt").write_text("hello\nworld\ntest")
        
        from src.bpe import load_corpus
        
        result = load_corpus(str(tmp_path / "corpus.txt"))
        
        assert len(result) == 3
        assert "hello" in result

    def test_load_empty_file(self, tmp_path):
        """Test loading an empty file"""
        (tmp_path / "empty.txt").write_text("")
        
        from src.bpe import load_corpus
        
        with pytest.raises(ValueError, match="Corpus file.*is empty"):
            load_corpus(str(tmp_path / "empty.txt"))

    def test_load_missing_file(self):
        """Test loading a non-existent file"""
        from src.bpe import load_corpus
        
        with pytest.raises(FileNotFoundError, match="Cannot find corpus file: nonexistent.txt"):
            load_corpus("nonexistent.txt")

    def test_load_single_line(self, tmp_path):
        """Test loading a single line file"""
        (tmp_path / "single.txt").write_text("only one word\n")
        
        from src.bpe import load_corpus
        
        result = load_corpus(str(tmp_path / "single.txt"))
        
        assert len(result) == 1


class TestGetVocab:
    def test_get_vocab_normal(self):
        """Test building vocabulary from normal corpus"""
        corpus = ["hello", "world", "hello"]
        
        from src.bpe import get_vocab
        
        vocab = get_vocab(corpus)
        
        assert ("h", "e", "l", "l", "o") in vocab
        assert ("w", "o", "r", "l", "d") in vocab

    def test_get_vocab_empty_corpus(self):
        """Test building vocabulary from empty corpus"""
        from src.bpe import get_vocab
        
        with pytest.raises(ValueError, match="Corpus cannot be empty"):
            get_vocab([])

    def test_get_vocab_single_char_words(self):
        """Test handling single character words"""
        corpus = ["a", "b", "c"]
        
        from src.bpe import get_vocab
        
        vocab = get_vocab(corpus)
        
        assert ("a",) in vocab


class TestGetPairCounts:
    def test_get_pair_counts_normal(self):
        """Test extracting bigram counts"""
        corpus = ["hello", "world"]
        vocab = {("h", "e", "l", "l", "o"): 1, ("w", "o", "r", "l", "d"): 1}
        
        from src.bpe import get_pair_counts
        
        pairs = get_pair_counts(vocab)
        
        assert ("h", "e") in pairs
        assert ("e", "l") in pairs

    def test_get_pair_counts_empty_vocab(self):
        """Test extracting bigrams from empty vocabulary"""
        from src.bpe import get_pair_counts
        
        with pytest.raises(ValueError, match="Vocabulary cannot be empty"):
            get_pair_counts({})

    def test_get_pair_counts_single_char_words_only(self):
        """Test handling vocab with only single character words (no pairs)"""
        corpus = ["a", "b"]
        vocab = {("a",): 1, ("b",): 1}
        
        from src.bpe import get_pair_counts
        
        pairs = get_pair_counts(vocab)
        
        assert len(pairs) == 0

    def test_get_pair_counts_repeated_words(self):
        """Test handling repeated words in corpus"""
        corpus = ["hello", "hello"]
        vocab = {("h", "e", "l", "l", "o"): 2}
        
        from src.bpe import get_pair_counts
        
        pairs = get_pair_counts(vocab)
        
        assert ("h", "e") in pairs


class TestIntegration:
    def test_full_pipeline(self, tmp_path):
        """Test the complete BPE pipeline"""
        (tmp_path / "test.txt").write_text("low\nlowest\nnewest\nwider\nnew\nlow\nlow")
        
        from src.bpe import load_corpus, get_vocab, get_pair_counts
        
        corpus = load_corpus(str(tmp_path / "test.txt"))
        vocab = get_vocab(corpus)
        pairs = get_pair_counts(vocab)
        
        assert len(corpus) == 7
        assert ("l", "o") in pairs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
