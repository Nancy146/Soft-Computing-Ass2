import os

from data_processing.data_loader import load_wdbc, save_csv

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RAW_PATH = os.path.normpath(os.path.join(PROJECT_DIR, "data", "wdbc.data"))
CLEAN_PATH = os.path.normpath(os.path.join(PROJECT_DIR, "data", "wdbc_clean.csv"))


def main():
    x, y, feature_names = load_wdbc(RAW_PATH)
    save_csv(CLEAN_PATH, x, y, feature_names, "diagnosis")
    print(f"Saved {x.shape[0]} rows, {x.shape[1]} features and the diagnosis column (1 = malignant, 0 = benign) to {CLEAN_PATH}")


if __name__ == "__main__":
    main()
