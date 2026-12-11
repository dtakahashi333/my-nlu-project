from bpe.nlu.bpe import encode, find_most_frequent_pair, load_corpus, get_vocab, get_pair_counts, merge_pair, train_bpe

# corpus = load_corpus("data/corpus.txt")
# print(corpus)
# vocab = get_vocab(corpus)
# print(vocab)
# pairs = get_pair_counts(vocab)
# print(pairs)
# pair = find_most_frequent_pair(pairs)
# print(pair)
# new_vocab = merge_pair(pair, vocab)
# print(new_vocab)

vocab, merges = train_bpe("data/corpus.txt", 20)

token = encode("lowest", merges)
print(token)