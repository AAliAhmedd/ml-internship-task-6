import matplotlib.pyplot as plt


def actual_vs_predicted(y_test, predictions):

    plt.figure(figsize=(8, 6))

    plt.scatter(y_test, predictions, alpha=0.5)

    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--",
    )

    plt.xlabel("Actual Values")

    plt.ylabel("Predicted Values")

    plt.title("Actual vs Predicted")

    plt.savefig("outputs/actual_vs_predicted.png")

    plt.show()


def residual_plot(y_test, predictions):

    residuals = y_test - predictions

    plt.figure(figsize=(8, 6))

    plt.scatter(predictions, residuals, alpha=0.5)

    plt.axhline(0, color="red", linestyle="--")

    plt.xlabel("Predicted Values")

    plt.ylabel("Residuals")

    plt.title("Residual Plot")

    plt.savefig("outputs/residual_plot.png")

    plt.show()


def residual_distribution(y_test, predictions):

    residuals = y_test - predictions

    plt.figure(figsize=(8, 6))

    plt.hist(residuals, bins=30)

    plt.title("Residual Distribution")

    plt.xlabel("Residual")

    plt.ylabel("Frequency")

    plt.savefig("outputs/residual_distribution.png")

    plt.show()