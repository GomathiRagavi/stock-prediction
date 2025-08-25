import numpy as np
from sklearn.preprocessing import MinMaxScaler

def normalize_data(data):
    """
    Normalize data range [0,1].
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    return scaler, scaled_data

def create_dataset(data, time_step=60):
    """
    Creates sequences for LSTM input.
    """
    X, y = [], []
    for i in range(time_step, len(data)):
        X.append(data[i - time_step:i, 0])
        y.append(data[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)
    return X, y
