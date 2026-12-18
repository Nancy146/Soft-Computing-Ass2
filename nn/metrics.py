import numpy as np

def to_labels(y: np.ndarray) -> np.ndarray:
    # Sigmoid output: 0.5 or more -> class 1, less than 0.5 -> class 0
    y = np.asarray(y).reshape(-1)
    return (y >= 0.5).astype(int)


# ---------------- Classification metrics ----------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_labels = to_labels(y_true)
    pred_labels = to_labels(y_pred)
    return float(np.mean(true_labels == pred_labels))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true_labels = to_labels(y_true)
    pred_labels = to_labels(y_pred)
    matrix = np.zeros((2, 2), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        matrix[t][p] += 1
    return matrix


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    true_positives = matrix[1][1]
    actually_1 = matrix[1].sum()
    return float(true_positives / actually_1) if actually_1 > 0 else 0.0
