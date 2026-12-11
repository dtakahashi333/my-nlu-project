# naive_bayes/nlu/tokenizer.py


def tokenize(text: str) -> list[str]:
    text = text.lower()

    tokens = []
    current_token = ""

    for char in text:
        if char.isalnum():
            current_token += char
        else:
            if current_token:
                tokens.append(current_token)
                current_token = ""

    if current_token:
        tokens.append(current_token)

    return tokens
