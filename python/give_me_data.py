"""
Simple utility file to set up data organization.
    
"""

import numpy as np
from collections.abc import Callable
import time
from numpy.typing import NDArray
from trainer import NeuralNetwork

def make_data() -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Makes the data

    Returns:
        the data in a tuple: (x_train, y_train, x_test, y_test)
    """

    with np.load("data/mnist.npz") as mnist:
        x_train = mnist["x_train"]
        y_train = mnist["y_train"]
        x_test = mnist["x_test"]
        y_test = mnist["y_test"]

    # reshape
    x_train = x_train.reshape(-1, 784).astype(np.float64) / 255
    x_test = x_test.reshape(-1, 784).astype(np.float64) / 255
    
    # one-hot encode
    y_train = np.eye(10)[y_train]

    return (
        x_train,
        y_train,
        x_test,
        y_test,
    )

def time_this(f: Callable[[], None]) -> float:
    """times a function's thread running time in nanoseconds

    Args:
        f: the function to time

    Returns:
        the total thread running time in nanoseconds
    """
    start = time.thread_time_ns()

    f()

    end = time.thread_time_ns()

    return end - start    

    

def accuracy(nn: NeuralNetwork, x_test: NDArray, y_test: NDArray) -> float:
    """Evaluates the accuracy of the neural network.

    Args:
        nn: the neural network to evaluate
        x_test: the input test data
        y_test: the expected output

    Returns:
        the percent of correct answers
    """

    return np.mean([
                       np.argmax(nn.recognize(x)) == y
                       for x, y in zip(x_test, y_test)
                   ])
