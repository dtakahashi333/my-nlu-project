# main.py

from naive_bayes.nlu.bag_of_words import BagOfWords

sentences = [
    "book a flight",
    "flight a book",
    "book book flight",
    "BOOK A FLIGHT",
]

bow = BagOfWords()
bow.fit(sentences)

print(bow.vocabulary)
