import numpy as np
def to_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.shape[1] == 1:
        return (y[:, 0] >= 0.5).astype(int)
    return np.argmax(y, axis=1)


# ---------------- Classification metrics ----------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_labels = to_labels(y_true)
    pred_labels = to_labels(y_pred)
    return float(np.mean(true_labels == pred_labels))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    true_labels = to_labels(y_true)
    pred_labels = to_labels(y_pred)
    n_classes = max(true_labels.max(), pred_labels.max()) + 1
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        matrix[t][p] += 1
    return matrix


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    scores = []
    for c in range(len(matrix)):
        tp = matrix[c][c]
        predicted_as_c = matrix[:, c].sum()          # TP + FP
        scores.append(tp / predicted_as_c if predicted_as_c > 0 else 0.0)
    return float(np.mean(scores))


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    scores = []
    for c in range(len(matrix)):
        tp = matrix[c][c]
        actually_c = matrix[c, :].sum()               # TP + FN
        scores.append(tp / actually_c if actually_c > 0 else 0.0)
    return float(np.mean(scores))


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    matrix = confusion_matrix(y_true, y_pred)
    scores = []
    for c in range(len(matrix)):
        tp = matrix[c][c]
        predicted_as_c = matrix[:, c].sum()
        actually_c = matrix[c, :].sum()
        p = tp / predicted_as_c if predicted_as_c > 0 else 0.0
        r = tp / actually_c if actually_c > 0 else 0.0
        scores.append(2 * p * r / (p + r) if (p + r) > 0 else 0.0)
    return float(np.mean(scores))


# ---------------- Regression metrics ----------------

def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))
