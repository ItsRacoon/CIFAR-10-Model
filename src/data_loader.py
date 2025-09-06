import pickle
import numpy as np
import os

def load_batch(filename):
    with open(filename, 'rb') as f:
        dict = pickle.load(f, encoding='bytes')
        X = dict[b'data']
        y = dict[b'labels']
        X = X.reshape(len(X), 3, 32, 32)   # N x 3 x 32 x 32
        X = np.transpose(X, (0, 2, 3, 1))  # N x 32 x 32 x 3
        return X, np.array(y)

def load_cifar10(data_dir):
    """Loads CIFAR-10 dataset and returns train/test sets."""
    X_train, y_train = [], []
    for i in range(1, 6):
        X, y = load_batch(os.path.join(data_dir, f"data_batch_{i}"))
        X_train.append(X)
        y_train.append(y)

    X_train = np.concatenate(X_train)
    y_train = np.concatenate(y_train)

    X_test, y_test = load_batch(os.path.join(data_dir, "test_batch"))

    # Normalize
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    return X_train, y_train, X_test, y_test
