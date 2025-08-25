from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os

def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_model(model, X_train, y_train, epochs=20, batch_size=32):
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
    return model

def save_model(model, ticker):
    os.makedirs('models', exist_ok=True)
    model.save(f'models/{ticker}_lstm_model.h5')
