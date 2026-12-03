"""Teste chaque fonction individuellement."""

import model_pipeline as mp

data = mp.load_data()
assert data.shape == (10000, 14)

data = mp.drop_useless_columns(data)
assert "Surname" not in data and "Geography" not in data

data = mp.encode_gender(data)
assert set(data["Gender"]) == {0, 1}

data = mp.remove_missing_values(data)
assert data.isna().sum().sum() == 0

x, y = mp.split_features_target(data)
assert x.shape == (10000, 9) and len(y) == 10000

x_train, x_test, y_train, y_test = mp.split_train_test(x, y)
assert len(x_train) == 8000 and len(x_test) == 2000

x_train, x_test = mp.scale_data(x_train, x_test)
assert abs(x_train.mean()) < 1e-9

model = mp.train_model(x_train, y_train)
accuracy = mp.evaluate_model(model, x_test, y_test)
assert accuracy > 0.80

mp.save_model(model, "test_model.joblib")
loaded = mp.load_model("test_model.joblib")
assert (loaded.predict(x_test) == model.predict(x_test)).all()
assert len(mp.predict(x_test, "test_model.joblib")) == 2000

print("Tous les tests sont passés.")
