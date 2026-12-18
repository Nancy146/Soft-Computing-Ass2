import csv
import numpy as np

WDBC_FEATURE_BASE_NAMES = ["radius", "texture", "perimeter", "area", "smoothness", "compactness",
                           "concavity", "concave points", "symmetry", "fractal dimension"]

WDBC_FEATURE_NAMES = ([f"mean {name}" for name in WDBC_FEATURE_BASE_NAMES]
                      + [f"{name} SE" for name in WDBC_FEATURE_BASE_NAMES]
                      + [f"worst {name}" for name in WDBC_FEATURE_BASE_NAMES])

WDBC_LABELS = {"M": 1.0, "B": 0.0}

CLEAN_LABELS = {"1": 1.0, "0": 0.0}


def load_csv(filepath: str, n_fields: int, label_column: int, label_map: dict, drop_columns: list,
             skip_header: bool = False):
    x_rows = []
    y_rows = []
    with open(filepath, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        first_line = 1
        if skip_header:
            next(reader)
            first_line = 2
        for line_number, row in enumerate(reader, start=first_line):
            if len(row) != n_fields:
                raise ValueError(f"Line {line_number}: expected {n_fields} fields, got {len(row)}")
            label = row[label_column]
            if label not in label_map:
                raise ValueError(f"Line {line_number}: unknown label {label!r}")
            y_rows.append([label_map[label]])
            x_rows.append([float(value) for i, value in enumerate(row)
                           if i != label_column and i not in drop_columns])
    x = np.array(x_rows, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("All feature values must be finite numbers")
    y = np.array(y_rows, dtype=np.float64)
    return x, y


def load_wdbc(filepath: str):
    x, y = load_csv(filepath, n_fields=32, label_column=1, label_map=WDBC_LABELS, drop_columns=[0])
    return x, y, list(WDBC_FEATURE_NAMES)


def save_csv(filepath: str, x: np.ndarray, y: np.ndarray, feature_names: list, label_name: str):
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(list(feature_names) + [label_name])
        for features, label in zip(x, y):
            writer.writerow([np.format_float_positional(value, trim="-") for value in features] + [str(int(label[0]))])


def load_wdbc_clean(filepath: str):
    x, y = load_csv(filepath, n_fields=31, label_column=30, label_map=CLEAN_LABELS, drop_columns=[],
                    skip_header=True)
    return x, y, list(WDBC_FEATURE_NAMES)
