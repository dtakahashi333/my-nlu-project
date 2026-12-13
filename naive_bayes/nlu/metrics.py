# naive_bayes/nlu/metrics.py


def confusion_matrix(y_true: list[str], y_pred: list[str]) -> list[list[int]]:

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    if len(y_true) == 0:
        raise ValueError("Input data cannot be empty")

    labels = sorted(set(y_true) | set(y_pred))

    matrix = [[0] * len(labels) for _ in range(len(labels))]

    label_to_index = {label: index for index, label in enumerate(labels)}

    for actual, predicted in zip(y_true, y_pred):
        matrix[label_to_index[actual]][label_to_index[predicted]] += 1

    return matrix


def accuracy_score(y_true: list[str], y_pred: list[str]) -> float:

    if len(y_true) != len(y_pred):
        raise ValueError("Input lengths must match")

    if len(y_true) == 0:
        raise ValueError("Input data cannot be empty")

    correct = sum(actual == predicted for actual, predicted in zip(y_true, y_pred))

    return correct / len(y_true)


def precision_score(
    y_true: list[str],
    y_pred: list[str],
    positive_label: str,
) -> float:

    if len(y_true) != len(y_pred):
        raise ValueError("Input lengths must match")

    if len(y_true) == 0:
        raise ValueError("Input data cannot be empty")

    true_positive = sum(
        actual == positive_label and predicted == positive_label
        for actual, predicted in zip(y_true, y_pred)
    )

    false_positive = sum(
        actual != positive_label and predicted == positive_label
        for actual, predicted in zip(y_true, y_pred)
    )

    denominator = true_positive + false_positive

    return true_positive / denominator if denominator else 0.0


def recall_score(
    y_true: list[str],
    y_pred: list[str],
    positive_label: str,
) -> float:

    if len(y_true) != len(y_pred):
        raise ValueError("Input lengths must match")

    if len(y_true) == 0:
        raise ValueError("Input data cannot be empty")

    true_positive = sum(
        actual == positive_label and predicted == positive_label
        for actual, predicted in zip(y_true, y_pred)
    )

    false_negative = sum(
        actual == positive_label and predicted != positive_label
        for actual, predicted in zip(y_true, y_pred)
    )

    denominator = true_positive + false_negative

    return true_positive / denominator if denominator else 0.0


def f1_score(
    y_true: list[str],
    y_pred: list[str],
    positive_label: str,
) -> float:

    precision = precision_score(y_true, y_pred, positive_label)
    recall = recall_score(y_true, y_pred, positive_label)

    denominator = precision + recall

    return 2 * precision * recall / denominator if denominator else 0.0
