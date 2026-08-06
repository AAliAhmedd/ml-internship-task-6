import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def evaluate_models(models, X_test, y_test):
    """
    Evaluate every trained model.
    """

    results = []

    predictions = {}

    for name, model in models.items():

        preds = model.predict(X_test)

        predictions[name] = preds

        mae = mean_absolute_error(y_test, preds)

        mse = mean_squared_error(y_test, preds)

        rmse = np.sqrt(mse)

        r2 = r2_score(y_test, preds)

        results.append(
            {
                "Model": name,
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "R2": r2,
            }
        )

    results_df = pd.DataFrame(results)

    return results_df, predictions