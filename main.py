from src.data_loader import load_data
from src.preprocessing import split_data
from src.models import train_models
from src.evaluation import evaluate_models
from src.visualization import (
    actual_vs_predicted,
    residual_plot,
    residual_distribution,
)
from src.utils import prediction_interval


def main():

    # -----------------------------
    # Load Dataset
    # -----------------------------
    print("=" * 60)
    print("Loading California Housing Dataset...")
    print("=" * 60)

    df = load_data()

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst Five Rows:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:")
    print(df.duplicated().sum())

    # -----------------------------
    # Train-Test Split
    # -----------------------------
    X_train, X_test, y_train, y_test = split_data(df)

    print("\nTraining Shape:", X_train.shape)
    print("Testing Shape :", X_test.shape)

    # -----------------------------
    # Train Models
    # -----------------------------
    models = train_models(X_train, y_train)

    # -----------------------------
    # Evaluate Models
    # -----------------------------
    results, predictions = evaluate_models(
        models,
        X_test,
        y_test,
    )

    print("\n")
    print("=" * 60)
    print("Model Performance")
    print("=" * 60)

    print(results.round(4))

    # -----------------------------
    # Best Model
    # -----------------------------
    best_model = "Random Forest"

    rf_predictions = predictions[best_model]

    rf_rmse = results.loc[
        results["Model"] == best_model,
        "RMSE"
    ].values[0]

    # -----------------------------
    # Residual Analysis
    # -----------------------------
    actual_vs_predicted(
        y_test,
        rf_predictions,
    )

    residual_plot(
        y_test,
        rf_predictions,
    )

    residual_distribution(
        y_test,
        rf_predictions,
    )

    # -----------------------------
    # Prediction Interval
    # -----------------------------
    lower, upper = prediction_interval(
        rf_predictions,
        rf_rmse,
    )

    print("\nSample Prediction Intervals\n")

    for i in range(10):

        print(
            f"Prediction: {rf_predictions[i]:.3f} | "
            f"95% Interval: [{lower[i]:.3f}, {upper[i]:.3f}]"
        )


if __name__ == "__main__":
    main()