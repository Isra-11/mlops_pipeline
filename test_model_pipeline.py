"""Tests unitaires du pipeline (exécutés avec pytest)."""

import pandas as pd

import model_pipeline as mp


def make_data():
    """Crée un petit jeu de données de 4 clients."""
    return pd.DataFrame(
        {
            "RowNumber": [1, 2, 3, 4],
            "CustomerId": [10, 11, 12, 13],
            "Surname": ["A", "B", "C", "D"],
            "Geography": ["France", "Spain", "France", "Germany"],
            "Gender": ["Female", "Male", "Female", "Male"],
            "Age": [20, 30, 40, 50],
            "Exited": [0, 1, 0, 1],
        }
    )


def test_drop_useless_columns():
    result = mp.drop_useless_columns(make_data())
    assert "Surname" not in result.columns
    assert "Geography" not in result.columns


def test_encode_gender():
    result = mp.encode_gender(make_data())
    assert list(result["Gender"]) == [0, 1, 0, 1]


def test_split_features_target():
    x, y = mp.split_features_target(make_data())
    assert "Exited" not in x.columns
    assert "CustomerId" not in x.columns
    assert list(y) == [0, 1, 0, 1]


def test_save_and_load_model(tmp_path):
    model = mp.train_model([[0], [1], [0], [1]], [0, 1, 0, 1])
    path = tmp_path / "model.joblib"
    mp.save_model(model, path)
    loaded = mp.load_model(path)
    assert list(loaded.predict([[0], [1]])) == [0, 1]
