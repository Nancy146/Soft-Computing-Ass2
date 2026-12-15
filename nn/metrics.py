import numpy as np

# Every metric takes (y_true, y_pred):
#   y_true = the true targets from the dataset
#   y_pred = the raw output of the network (net.predict(x))
# Classification metrics first turn both into class labels with to_labels().


def to_labels(y: np.ndarray) -> np.ndarray:
    """Turns network outputs (or targets) into class labels 0, 1, 2, ...

    - One output column (sigmoid, binary problem): label = 1 if value >= 0.5 else 0
    - Several output columns (one neuron per class): label = index of the biggest value
    """
    y = np.asarray(y)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.shape[1] == 1:
        return (y[:, 0] >= 0.5).astype(int)
    return np.argmax(y, axis=1)


# ---------------- Classification metrics ----------------

def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of examples whose predicted class is correct."""
    true_labels = to_labels(y_true)
    pred_labels = to_labels(y_pred)
    return float(np.mean(true_labels == pred_labels))


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """matrix[i][j] = number of examples of true class i predicted as class j."""
    true_labels = to_labels(y_true)
    pred_labels = to_labels(y_pred)
    n_classes = max(true_labels.max(), pred_labels.max()) + 1
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        matrix[t][p] += 1
    return matrix


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """precision of a class = TP / (TP + FP), averaged over all classes (macro)."""
    matrix = confusion_matrix(y_true, y_pred)
    scores = []
    for c in range(len(matrix)):
        tp = matrix[c][c]
        predicted_as_c = matrix[:, c].sum()          # TP + FP
        scores.append(tp / predicted_as_c if predicted_as_c > 0 else 0.0)
    return float(np.mean(scores))


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """recall of a class = TP / (TP + FN), averaged over all classes (macro)."""
    matrix = confusion_matrix(y_true, y_pred)
    scores = []
    for c in range(len(matrix)):
        tp = matrix[c][c]
        actually_c = matrix[c, :].sum()               # TP + FN
        scores.append(tp / actually_c if actually_c > 0 else 0.0)
    return float(np.mean(scores))


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 of a class = 2 * P * R / (P + R), averaged over all classes (macro)."""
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
