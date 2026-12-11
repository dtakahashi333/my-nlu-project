# bpe/nlu/embedding.py

import random


def create_embedding_table(vocab_size: int, embedding_dim: int) -> list[list[float]]:

    table = []

    for _ in range(vocab_size):

        vector = []

        for _ in range(embedding_dim):
            vector.append(random.uniform(-1.0, 1.0))

        table.append(vector)

    return table


def get_embedding(token_id: int, embedding_table) -> list[float]:
    return embedding_table[token_id]


def average_vectors(vectors: list[list[float]]) -> list[float]:

    dim = len(vectors[0])

    result = [0] * dim

    for vector in vectors:
        for i in range(len(vector)):
            result[i] += vector[i]

    for i in range(len(result)):
        result[i] /= len(vectors)

    return result
