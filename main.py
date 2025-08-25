import sys
import datetime
import numpy as np
from scripts.data_fetcher import fetch_stock_data, save_data
from scripts.preprocess import normalize_data, create_dataset
from scripts.lstm_model import build_model, train_model, save_model
from scripts.plotting import plot_results

def main():
    print("Stock Price Prediction Using LSTM")

    ticker = input("Enter stock ticker (e.g., AAPL, INFY.NS, RELIANCE.NS): ").strip().upper()
    start_date = input("Enter start date (YYYY-MM-DD): ").strip()
    end_date = input("Enter end date (YYYY-MM-DD): ").strip()

    # Validate date input
    try:
        datetime.datetime.strptime(start_date, '%Y-%m-%d')
        datetime.datetime.strptime(end_date, '%Y-%m-%d')
    except ValueError:
        print("Invalid date format. Use YYYY-MM-DD.")
        sys.exit(1)

    try:
        data = fetch_stock_data(ticker, start_date, end_date)
    except Exception as e:
        print(str(e))
        sys.exit(1)

    save_data(data, ticker)

    scaler, scaled_data = normalize_data(data.values)
    time_step = 60

    if len(scaled_data) <= time_step:
        print(f"Not enough data points ({len(scaled_data)}) for the time step: {time_step}.")
        sys.exit(1)

    X, y = create_dataset(scaled_data, time_step)

    # 80-20 train-test split
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model = build_model(input_shape=(X_train.shape[1], 1))
    model = train_model(model, X_train, y_train, epochs=20, batch_size=32)
    save_model(model, ticker)

    # Predict on test data
    predicted = model.predict(X_test)
    predicted_price = scaler.inverse_transform(predicted)
    actual_price = scaler.inverse_transform(y_test.reshape(-1,1))

    # Predict next 30 days
    future_days = 30
    last_60_days = scaled_data[-time_step:]
    temp_input = list(last_60_days.flatten())
    future_predictions = []

    for _ in range(future_days):
        x_input = np.array(temp_input[-time_step:]).reshape(1, time_step, 1)
        next_pred = model.predict(x_input)[0][0]
        temp_input.append(next_pred)
        future_predictions.append(next_pred)

    future_predictions = np.array(future_predictions).reshape(-1, 1)
    future_predictions_actual = scaler.inverse_transform(future_predictions)

    plot_results(actual_price, predicted_price, ticker, future_predictions_actual)

if __name__ == "__main__":
    main()
