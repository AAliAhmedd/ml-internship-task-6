def prediction_interval(predictions, rmse, confidence=1.96):
    """
    Approximate prediction intervals using RMSE.
    """

    lower = predictions - confidence * rmse

    upper = predictions + confidence * rmse

    return lower, upper