"""
This file has the necessary information to perform training with a generic neural network.

@author Roman Bureacov 
@version 2026-12-16
"""

import numpy as np
from numpy.typing import NDArray

relu = lambda x: np.maximum(0, x)
drelu = lambda x: (x > 0).astype(float) # to allow for operation on matrices
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

class NeuralNetwork:
    """A basic neural network learning interface.

    Contruction of the generic neural network to perform learning

    """
    
    def __init__(self,
                 layers: list[int],
                 random_device: np.random.Generator | None = None
        ):
        """The initializer for the neural network

        Args:
            layers: The layers of the neural network as number of nodes per layer.
                The first first entry is the input, the last entry is the output.
            random_device: the random device to use when generating the initial
                weights and biases. If none is provided one is created.
        """
        self.layers = layers.copy()
        if random_device is None:
            random_device = np.random.default_rng()

        self.weights = {
            i : random_device.normal(
                0,
                np.sqrt(2 / self.layers[i - 1]),
                (self.layers[i], self.layers[i - 1])
            )
            for i in range(1, len(self.layers))
        }

        self.biases = {
            i : np.zeros(self.layers[i])
            for i in range(1, len(layers))
        }
        
    def learn(self,
            train_data: NDArray[np.float64],
            expected: NDArray[np.float64],
            mu: float,
            iterations: int,
            shuffle: bool = False,
            sample_size: int = 0,
            random_device: np.random.Generator | None  = None
        ):
        """Instructs this neural network to train on given data

        Args:
            train_data: the two-rank tensor of data to train on
            expected: the two-rank tensor of expected output vectors for each data point in the data
            mu: the learning rate
            iterations: the number of iterations to perform
            shuffle: if the data should be shuffled between epochs
            sample_size: the size of samples, if using SGD. 0 means to use the entire training data
                as a sample.
            random_device: the random device to be used during shuffling.
                If none is provided one is created.
        """
        if train_data.ndim != 2:
            raise ValueError("Training data must be a two-rank tensor")
        if expected.ndim != 2:
            raise ValueError("Expected data must be a two-rank tensor")
        if train_data.shape[1] != self.layers[0]:
            raise ValueError("Invalid input dimensions (training data)")
        if expected.shape[1] != self.layers[-1]:
            raise ValueError("Unexpected output dimensions (expected data)")
        if train_data.shape[0] != expected.shape[0]:
            raise ValueError("Miscmatched sample counts on training data and expected data")

        l = len(self.layers) - 1
        n = len(train_data)
        if sample_size == 0: sample_size = n

        random_device = None if shuffle is False else (
            np.random.default_rng() if random_device is None else random_device
        )
        
        for epoch in range(iterations):
            permutation = (
                random_device.permutation(len(train_data))
                if shuffle
                else range(len(train_data))
            )

            dW = {
                i : np.zeros_like(self.weights[i])
                for i in range(1, len(self.layers))
            }
            db = {
                i : np.zeros_like(self.biases[i])
                for i in range(1, len(self.layers))
            }
                
            for sample_index in range(sample_size):
                index = permutation[sample_index] # find the random index
                x = train_data[index]

                # forward propogate
                # intermediate activations
                a = {0 : x}

                for i in range(1, l):
                    z_i = self.weights[i] @ a[i - 1] + self.biases[i]
                    a[i] = relu(z_i)

                # final result
                z = self.weights[l] @ a[l - 1] + self.biases[l]

                # backward propogate
                o = softmax(z)
                y = expected[index]
                dz = o - y

                for i in range(l, 0, -1):
                    # influences
                    dW[i] += np.outer(dz, a[i - 1]) / sample_size
                    db[i] += dz / sample_size
                        
                    # find the next layer
                    if i > 1: # prevents excess computation
                        da = self.weights[i].T @ dz
                        dz = da * drelu(a[i - 1])

            # now update the weights
            for i in range(1, len(self.layers)):
                self.weights[i] -= mu * dW[i] 
                self.biases[i] -= mu * db[i] 

    
    def recognize(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Instructs this network to provide an output for the input.

        Args:
            input: the input vector for this neural network to operate on

        Returns:
            the resulting vector after running the input vector on this neural network
        """

        l = len(self.layers) - 1
        # intermediate activations
        a = x
        
        for i in range(1, l):
            z_i = self.weights[i] @ a + self.biases[i]
            a = relu(z_i)

        # final result
        z = self.weights[l] @ a + self.biases[l]

        return z

