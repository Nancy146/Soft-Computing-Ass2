import os
import time
import numpy as np

from data_processing.data_loader import load_wdbc_clean
from nn.activations import Sigmoid
from nn.layers import Dense
from nn.losses import MSE
from nn.metrics import accuracy, confusion_matrix
from nn.network import NeuralNetwork
from nn.optimizers import SGD
from nn.preprocessing import Scaler, StandardScaler, train_test_split

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_PATH = os.path.normpath(os.path.join(PROJECT_DIR, "data", "wdbc_clean.csv"))
RESULTS_DIR = os.path.normpath(os.path.join(PROJECT_DIR, "results"))

SPLIT_SEEDS = [1, 2, 3, 4, 5]
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.2
HIDDEN_SIZES = [2, 4, 8, 16, 32]
HIDDEN_UNITS = 8
LEARNING_RATE = 0.15
EPOCH_OPTIONS = [5, 10, 25, 50, 100, 200]


def build_network(n_inputs, hidden_units, epochs):
    return NeuralNetwork(
        layers=[Dense(n_inputs, hidden_units, init="random"), Sigmoid(),
                Dense(hidden_units, 1, init="random"), Sigmoid()],
        loss=MSE(),
        optimizer=SGD(),
        learning_rate=LEARNING_RATE,
        batch_size=1,
        epochs=epochs,
        shuffle=False,
    )


def evaluate_network(net, x, y):
    results = net.evaluate(x, y, metrics=[accuracy])
    matrix = confusion_matrix(y, net.predict(x))
    results["malignant_recall"] = float(matrix[1, 1] / matrix[1].sum())
    return results, matrix


def validation_scores(x, y, hidden_units, epochs):
    scores = []
    for seed in SPLIT_SEEDS:
        x_train, _, y_train, _ = train_test_split(x, y, test_size=TEST_SIZE, seed=seed)
        x_fit, x_val, y_fit, y_val = train_test_split(x_train, y_train, test_size=VALIDATION_SIZE, seed=seed)
        scaler = StandardScaler().fit(x_fit)
        net = build_network(x.shape[1], hidden_units, epochs)
        net.fit(scaler.transform(x_fit), y_fit)
        results, _ = evaluate_network(net, scaler.transform(x_val), y_val)
        scores.append(results)
    return scores


def run_epochs_validation(x, y, hidden_units, epoch_options):
    return [(epochs, validation_scores(x, y, hidden_units, epochs)) for epochs in epoch_options]


def choose_epochs(table):
    return min(table, key=lambda row: np.mean([s["loss"] for s in row[1]]))[0]


def run_hidden_size_validation(x, y, epochs):
    return [(hidden_units, validation_scores(x, y, hidden_units, epochs)) for hidden_units in HIDDEN_SIZES]


def print_validation_table(table, label):
    for value, scores in table:
        print(f"{label} {value:>3}: validation loss {mean_std([s['loss'] for s in scores])}"
              f" | accuracy {mean_std([s['accuracy'] for s in scores])}"
              f" | malignant recall {mean_std([s['malignant_recall'] for s in scores])}")


def run_test_split(x, y, seed, epochs, verbose=False):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=TEST_SIZE, seed=seed)
    scaler = StandardScaler().fit(x_train)
    net = build_network(x.shape[1], HIDDEN_UNITS, epochs)
    start = time.perf_counter()
    history = net.fit(scaler.transform(x_train), y_train, verbose=verbose)
    seconds = time.perf_counter() - start
    results, matrix = evaluate_network(net, scaler.transform(x_test), y_test)
    majority_class = 1.0 if np.mean(y_train) > 0.5 else 0.0
    results["majority_accuracy"] = float(np.mean(y_test == majority_class))
    results["final_train_loss"] = history["loss"][-1]
    results["seconds"] = seconds
    return {"net": net, "scaler": scaler, "x_test": x_test, "y_test": y_test,
            "results": results, "matrix": matrix}


def save_and_reload_check(run, directory):
    os.makedirs(directory, exist_ok=True)
    model_path = os.path.join(directory, "baseline_model.json")
    scaler_path = os.path.join(directory, "baseline_scaler.json")
    run["net"].save(model_path)
    run["scaler"].save(scaler_path)
    loaded_net = NeuralNetwork.load(model_path)
    loaded_scaler = Scaler.load(scaler_path)
    before = run["net"].predict(run["scaler"].transform(run["x_test"]))
    after = loaded_net.predict(loaded_scaler.transform(run["x_test"]))
    return model_path, scaler_path, bool(np.array_equal(before, after))


def mean_std(values):
    return f"{np.mean(values):.4f} ± {np.std(values):.4f}"


def main():
    total_start = time.perf_counter()
    x, y, _ = load_wdbc_clean(DATA_PATH)
    print(f"Data: {x.shape[0]} patients, {x.shape[1]} features, {int(np.sum(y == 1))} malignant, {int(np.sum(y == 0))} benign")
    print(f"Settings: Dense(30, {HIDDEN_UNITS}) Sigmoid Dense({HIDDEN_UNITS}, 1) Sigmoid | MSE | SGD | learning rate {LEARNING_RATE}"
          f" | batch size 1 | no shuffling | split seeds {SPLIT_SEEDS}")
    print("Note: every run starts from the same initial weights because Dense uses a fixed seed (42)")

    print(f"\n=== Preliminary validation results: number of epochs, {HIDDEN_UNITS} hidden neurons (validation part of the training data only) ===")
    epochs_table = run_epochs_validation(x, y, HIDDEN_UNITS, EPOCH_OPTIONS)
    print_validation_table(epochs_table, "epochs")
    epochs = choose_epochs(epochs_table)
    print(f"Chosen number of epochs (lowest mean validation loss): {epochs}")

    print(f"\n=== Preliminary validation results: hidden-layer size, {epochs} epochs (validation part of the training data only) ===")
    print_validation_table(run_hidden_size_validation(x, y, epochs), "hidden")

    print(f"\n=== Final test results: baseline NN with {HIDDEN_UNITS} hidden neurons, {epochs} epochs ===")
    runs = []
    for seed in SPLIT_SEEDS:
        print(f"\n--- split seed {seed} ---")
        run = run_test_split(x, y, seed, epochs, verbose=True)
        r = run["results"]
        print(f"test loss {r['loss']:.4f} | test accuracy {r['accuracy']:.4f} | malignant recall {r['malignant_recall']:.4f}"
              f" | majority baseline {r['majority_accuracy']:.4f} | training time {r['seconds']:.1f} s")
        print("confusion matrix (rows: true benign, malignant | columns: predicted benign, malignant):")
        print(run["matrix"])
        runs.append(run)

    print(f"\n=== Summary over {len(runs)} test splits ===")
    for key, label in [("loss", "test loss"), ("accuracy", "test accuracy"),
                       ("malignant_recall", "malignant recall"), ("majority_accuracy", "majority baseline")]:
        print(f"{label}: {mean_std([run['results'][key] for run in runs])}")

    model_path, scaler_path, identical = save_and_reload_check(runs[0], RESULTS_DIR)
    print(f"\nSaved model to {model_path}")
    print(f"Saved scaler to {scaler_path}")
    print(f"Reloaded model and scaler give identical predictions: {identical}")

    print("\nSample predictions (split seed 1, first 5 test patients):")
    probabilities = runs[0]["net"].predict(runs[0]["scaler"].transform(runs[0]["x_test"][:5]))
    for i, probability in enumerate(probabilities[:, 0]):
        predicted = "malignant" if probability >= 0.5 else "benign"
        actual = "malignant" if runs[0]["y_test"][i, 0] == 1.0 else "benign"
        print(f"patient {i + 1}: output {probability:.4f} -> predicted {predicted}, actual {actual}")

    print(f"\nTotal runtime: {time.perf_counter() - total_start:.1f} s")


if __name__ == "__main__":
    main()
