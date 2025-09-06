import numpy as np

def one_hot_encode(labels, num_classes=10):
    """
    Convert integer labels into one-hot encoded vectors.

    Example:
    Input: [3, 5, 0]
    Output:
    [[0,0,0,1,0,0,0,0,0,0],
     [0,0,0,0,0,1,0,0,0,0],
     [1,0,0,0,0,0,0,0,0,0]]
    """
    one_hot = np.zeros((labels.shape[0], num_classes))
    one_hot[np.arange(labels.shape[0]), labels] = 1
    return one_hot
