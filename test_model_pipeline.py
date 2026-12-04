"""Tests unitaires : un cas normal et au moins un cas limite par fonction."""

import numpy as np
import pandas as pd
import pytest

import model_pipeline as mp


def make_data(n=4):
    """Petit jeu de données de n clients."""
    return pd.DataFrame(
        {
            "RowNumber": list(range(1, n + 1)),
            "CustomerId": list(range(10, 10 + n)),
            "Surname": ["A"] * n,
            "Geography": (["France", "Spain", "France", "Germany"] * n)[:n],
            "Gender": (["Female", "Male"] * n)[:n],
            "Age": [20 + i for i in range(n)],
            "Exited": ([0, 1] * n)[:n],
        }
    )


def make_csv(path, n=60):
    """Écrit un faux CSV complet de n clients (classes 0 et 1 présentes)."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "RowNumber": range(1, n + 1),
            "CustomerId": range(100, 100 + n),
            "Surname": ["X"] * n,
            "CreditScore": rng.integers(350, 850, n),
            "Geography": rng.choice(["France", "Spain", "Germany"], n),
            "Gender": rng.choice(["Female", "Male"], n),
            "Age": rng.integers(18, 80, n),
            "Tenure": rng.integers(0, 10, n),
            "Balance": rng.random(n) * 100000,
            "NumOfProducts": rng.integers(1, 4, n),
            "HasCrCard": rng.integers(0, 2, n),
            "IsActiveMember": rng.integers(0, 2, n),
            "EstimatedSalary": rng.random(n) * 100000,
            "Exited": [0, 1] * (n // 2),
        }
    )
    data.to_csv(path, index=False)
    return path


@pytest.fixture
def trained(tmp_path):
    """Données préparées et modèle entraîné sur un faux CSV."""
    csv = make_csv(tmp_path / "data.csv")
    x_train, x_test, y_train, y_test = mp.prepare_data(str(csv))
    return mp.train_model(x_train, y_train), x_test, y_test


# ---------- load_data ----------


def test_load_data_normal(tmp_path):
    csv = make_csv(tmp_path / "data.csv", n=10)
    assert mp.load_data(str(csv)).shape == (10, 14)


def test_load_data_missing_file():
    with pytest.raises(FileNotFoundError):
        mp.load_data("fichier_inexistant.csv")


# ---------- drop_useless_columns ----------


def test_drop_useless_columns_normal():
    result = mp.drop_useless_columns(make_data())
    assert "Surname" not in result and "Geography" not in result


def test_drop_useless_columns_missing_column():
    with pytest.raises(KeyError):
        mp.drop_useless_columns(make_data().drop(columns=["Surname"]))


# ---------- encode_gender ----------


def test_encode_gender_normal():
    assert list(mp.encode_gender(make_data(2))["Gender"]) == [0, 1]


def test_encode_gender_keeps_original():
    data = make_data()
    mp.encode_gender(data)
    assert data["Gender"].iloc[0] == "Female"


# ---------- remove_missing_values ----------


def test_remove_missing_values_normal():
    data = make_data()
    data.loc[0, "Age"] = np.nan
    assert len(mp.remove_missing_values(data)) == 3


def test_remove_missing_values_nothing_to_remove():
    assert len(mp.remove_missing_values(make_data())) == 4


# ---------- split_features_target ----------


def test_split_features_target_normal():
    x, y = mp.split_features_target(make_data())
    assert "Exited" not in x and "CustomerId" not in x and "RowNumber" not in x
    assert list(y) == [0, 1, 0, 1]


def test_split_features_target_no_target():
    with pytest.raises(KeyError):
        mp.split_features_target(make_data().drop(columns=["Exited"]))


# ---------- split_train_test ----------


def test_split_train_test_sizes():
    x, y = pd.DataFrame({"a": range(10)}), pd.Series(range(10))
    x_train, x_test, _, _ = mp.split_train_test(x, y)
    assert (len(x_train), len(x_test)) == (8, 2)


def test_split_train_test_reproducible():
    x, y = pd.DataFrame({"a": range(10)}), pd.Series(range(10))
    first = mp.split_train_test(x, y)[1]
    second = mp.split_train_test(x, y)[1]
    assert list(first["a"]) == list(second["a"])


# ---------- scale_data ----------


def test_scale_data_normal(tmp_path):
    x_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    x_test = pd.DataFrame({"a": [2.5]})
    scaled_train, _ = mp.scale_data(x_train, x_test, str(tmp_path / "s.joblib"))
    assert abs(scaled_train.mean()) < 1e-9
    assert (tmp_path / "s.joblib").exists()


def test_scale_data_uses_train_statistics(tmp_path):
    x_train = pd.DataFrame({"a": [0.0, 10.0]})
    x_test = pd.DataFrame({"a": [5.0]})
    _, scaled_test = mp.scale_data(x_train, x_test, str(tmp_path / "s.joblib"))
    assert scaled_test[0][0] == 0.0


# ---------- prepare_data ----------


def test_prepare_data_normal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = make_csv(tmp_path / "data.csv", n=50)
    x_train, x_test, y_train, y_test = mp.prepare_data(str(csv))
    assert (len(x_train), len(x_test)) == (40, 10)
    assert x_train.shape[1] == 9 and len(y_train) == 40


def test_prepare_data_missing_file():
    with pytest.raises(FileNotFoundError):
        mp.prepare_data("fichier_inexistant.csv")


# ---------- build_model ----------


def test_build_model_default():
    assert mp.build_model().n_estimators == 100


def test_build_model_custom():
    assert mp.build_model(n_estimators=5).n_estimators == 5


# ---------- train_model ----------


def test_train_model_normal():
    model = mp.train_model([[0], [1], [0], [1]], [0, 1, 0, 1])
    assert list(model.predict([[0], [1]])) == [0, 1]


def test_train_model_empty_data():
    with pytest.raises(ValueError):
        mp.train_model([], [])


# ---------- compute_accuracy ----------


def test_compute_accuracy_perfect():
    assert mp.compute_accuracy([0, 1, 1], [0, 1, 1]) == 1.0


def test_compute_accuracy_all_wrong():
    assert mp.compute_accuracy([0, 1], [1, 0]) == 0.0


# ---------- show_detailed_metrics ----------


def test_show_detailed_metrics_normal(capsys):
    mp.show_detailed_metrics([0, 1, 1, 0], [0, 1, 0, 0])
    out = capsys.readouterr().out
    assert "Confusion matrix" in out and "Classification report" in out


def test_show_detailed_metrics_single_class(capsys):
    mp.show_detailed_metrics([0, 0], [0, 0])
    assert "Confusion matrix" in capsys.readouterr().out


# ---------- evaluate_model ----------


def test_evaluate_model_normal(trained):
    model, x_test, y_test = trained
    assert 0.0 <= mp.evaluate_model(model, x_test, y_test) <= 1.0


def test_evaluate_model_wrong_features(trained):
    model, _, y_test = trained
    with pytest.raises(ValueError):
        mp.evaluate_model(model, np.zeros((len(y_test), 3)), y_test)


# ---------- save_model / load_model ----------


def test_save_and_load_model(tmp_path):
    model = mp.train_model([[0], [1], [0], [1]], [0, 1, 0, 1])
    path = tmp_path / "model.joblib"
    mp.save_model(model, str(path))
    assert list(mp.load_model(str(path)).predict([[0], [1]])) == [0, 1]


def test_load_model_missing_file():
    with pytest.raises(FileNotFoundError):
        mp.load_model("modele_inexistant.joblib")


# ---------- predict ----------


def test_predict_normal(tmp_path):
    model = mp.train_model([[0], [1], [0], [1]], [0, 1, 0, 1])
    path = tmp_path / "model.joblib"
    mp.save_model(model, str(path))
    assert list(mp.predict([[1], [0]], str(path))) == [1, 0]


def test_predict_wrong_features(tmp_path):
    model = mp.train_model([[0], [1], [0], [1]], [0, 1, 0, 1])
    path = tmp_path / "model.joblib"
    mp.save_model(model, str(path))
    with pytest.raises(ValueError):
        mp.predict([[1, 2, 3]], str(path))
