from src.bpe import load_corpus, get_vocab, get_pair_counts

corpus = load_corpus("data/corpus.txt")
print(corpus)
vocab = get_vocab(corpus)
print(vocab)
pairs = get_pair_counts(vocab)
print(pairs)
