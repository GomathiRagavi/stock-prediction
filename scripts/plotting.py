import matplotlib.pyplot as plt
import os
import numpy as np

def plot_results(actual, predicted, ticker, future_predictions=None):
    """
    Plot actual, predicted, and optionally future predicted prices.
    """
    plt.figure(figsize=(12,6))

    plt.plot(actual, label='Actual Price')
    plt.plot(predicted, label='Predicted Price')

    if future_predictions is not None:
        future_x = np.arange(len(actual) + len(predicted), len(actual) + len(predicted) + len(future_predictions))
        plt.plot(future_x, future_predictions, label='Future 30 Days Prediction', linestyle='--')

    plt.title(f'{ticker} Stock Price Prediction')
    plt.xlabel('Time Steps')
    plt.ylabel('Price')
    plt.legend()
    os.makedirs('plots', exist_ok=True)
    plt.savefig(f'plots/{ticker}_prediction_with_future.png')
    plt.show()
