"""Point d'entrée : exécute les étapes du pipeline via la ligne de commande."""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def parse_arguments():
    """Définit et lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline de prédiction du churn")
    parser.add_argument("--prepare", action="store_true", help="Prepare the data")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--predict", action="store_true", help="Predict on test data")
    parser.add_argument("--save", action="store_true", help="Save the model")
    parser.add_argument("--load", action="store_true", help="Load the model")
    return parser, parser.parse_args()


def run_prepare():
    """Prépare les données."""
    prepare_data()
    print("Data prepared.")


def run_train():
    """Prépare les données, entraîne le modèle et le sauvegarde."""
    x_train, _, y_train, _ = prepare_data()
    model = train_model(x_train, y_train)
    save_model(model)
    print("Model trained and saved.")


def run_evaluate():
    """Charge le modèle sauvegardé et l'évalue."""
    _, x_test, _, y_test = prepare_data()
    model = load_model()
    evaluate_model(model, x_test, y_test)


def run_predict():
    """Prédit sur les données de test avec le modèle sauvegardé."""
    _, x_test, _, _ = prepare_data()
    predictions = predict(x_test)
    print(f"10 premières prédictions : {predictions[:10]}")
    print(f"Clients prédits comme partants : {predictions.sum()} / {len(predictions)}")


def main():
    """Lance les étapes demandées."""
    parser, args = parse_arguments()

    if not any(vars(args).values()):
        parser.print_help()
        return

    if args.prepare:
        run_prepare()
    if args.train or args.save:
        run_train()
    if args.evaluate:
        run_evaluate()
    if args.predict:
        run_predict()
    if args.load:
        load_model()


if __name__ == "__main__":
    main()
