from data_processing.data_loader import load_wdbc_clean
from experiments.baseline_wdbc import (DATA_PATH, HIDDEN_SIZES, SPLIT_SEEDS, choose_epochs, run_epochs_validation,
                                       run_hidden_size_validation, run_test_split, save_and_reload_check)


def test_run_test_split_smoke():
    x, y, _ = load_wdbc_clean(DATA_PATH)
    run = run_test_split(x, y, seed=1, epochs=2)
    r = run["results"]
    assert run["y_test"].shape == (114, 1)
    assert run["matrix"].shape == (2, 2)
    assert run["matrix"].sum() == 114
    for key in ["loss", "accuracy", "malignant_recall", "majority_accuracy"]:
        assert 0.0 <= r[key] <= 1.0
    assert r["seconds"] > 0


def test_save_and_reload_check_gives_identical_predictions(tmp_path):
    x, y, _ = load_wdbc_clean(DATA_PATH)
    run = run_test_split(x, y, seed=1, epochs=2)
    model_path, scaler_path, identical = save_and_reload_check(run, str(tmp_path))
    assert identical
    assert model_path.startswith(str(tmp_path)) and scaler_path.startswith(str(tmp_path))


def test_hidden_size_validation_smoke():
    x, y, _ = load_wdbc_clean(DATA_PATH)
    table = run_hidden_size_validation(x, y, epochs=1)
    assert [hidden_units for hidden_units, _ in table] == HIDDEN_SIZES
    assert all(len(scores) == len(SPLIT_SEEDS) for _, scores in table)
    assert all(0.0 <= s["accuracy"] <= 1.0 for _, scores in table for s in scores)


def test_epochs_validation_smoke():
    x, y, _ = load_wdbc_clean(DATA_PATH)
    table = run_epochs_validation(x, y, hidden_units=4, epoch_options=[1, 2])
    assert [epochs for epochs, _ in table] == [1, 2]
    assert all(len(scores) == len(SPLIT_SEEDS) for _, scores in table)
    assert choose_epochs(table) in [1, 2]


def test_choose_epochs_picks_lowest_mean_validation_loss():
    table = [(10, [{"loss": 0.3}, {"loss": 0.1}]), (20, [{"loss": 0.1}, {"loss": 0.1}]), (30, [{"loss": 0.5}, {"loss": 0.0}])]
    assert choose_epochs(table) == 20
