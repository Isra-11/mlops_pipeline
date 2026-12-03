import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


def load_data(data_path="Churn_Modelling.csv"):
    """Charge le fichier CSV et retourne un DataFrame."""
    return pd.read_csv(data_path)


def drop_useless_columns(data):
    """Supprime les colonnes Surname et Geography."""
    return data.drop(["Surname", "Geography"], axis=1)


def encode_gender(data):
    """Encode la colonne Gender : Female -> 0, Male -> 1."""
    data = data.copy()
    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])
    return data


def remove_missing_values(data):
    """Supprime les lignes contenant des valeurs manquantes."""
    return data.dropna()


def split_features_target(data):
    """Sépare les caractéristiques (X) et la cible (y)."""
    x = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]
    return x, y


def split_train_test(x, y, test_size=0.2, random_state=1):
    """Divise les données : 80 % entraînement, 20 % test."""
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def scale_data(x_train, x_test, scaler_path="scaler.joblib"):
    """Normalise les données et sauvegarde le scaler.

    Le scaler apprend uniquement sur les données d'entraînement.
    """
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    joblib.dump(scaler, scaler_path)
    return x_train_scaled, x_test_scaled


def prepare_data(data_path="Churn_Modelling.csv"):
    """Charge et prétraite les données.

    Retourne : x_train_scaled, x_test_scaled, y_train, y_test
    """
    data = load_data(data_path)
    data = drop_useless_columns(data)
    data = encode_gender(data)
    data = remove_missing_values(data)
    x, y = split_features_target(data)
    x_train, x_test, y_train, y_test = split_train_test(x, y)
    x_train_scaled, x_test_scaled = scale_data(x_train, x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test


def build_model(n_estimators=100, random_state=1):
    """Crée un RandomForest non entraîné."""
    return RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)


def train_model(x_train, y_train):
    """Entraîne le modèle et le retourne."""
    model = build_model()
    model.fit(x_train, y_train)
    return model


def compute_accuracy(y_test, y_pred):
    """Retourne la proportion de prédictions correctes."""
    return accuracy_score(y_test, y_pred)


def show_detailed_metrics(y_test, y_pred):
    """Affiche la matrice de confusion et le rapport de classification."""
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification report:")
    print(classification_report(y_test, y_pred))


def evaluate_model(model, x_test, y_test):
    """Évalue le modèle sur les données de test et retourne l'accuracy."""
    y_pred = model.predict(x_test)
    accuracy = compute_accuracy(y_test, y_pred)
    print(f"Accuracy: {accuracy}")
    show_detailed_metrics(y_test, y_pred)
    return accuracy


def save_model(model, model_path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    """Charge un modèle sauvegardé et le retourne."""
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features, model_path="model.joblib"):
    """Prédit la classe (0 = reste, 1 = quitte) de données déjà normalisées."""
    model = load_model(model_path)
    return model.predict(features)
