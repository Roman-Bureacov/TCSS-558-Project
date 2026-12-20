Here is described how to do some tests and stuffs

This is based on the implementation at 2026-12-18T04:07

# Importing the MNIST numbers

First, you will require numpy

```py
import numpy as np
```

To import the mnist numbers:

```py
with np.load("data/mnist.npz") as mnist:
    x_train = mnist["x_train"]
    y_train = mnist["y_train"]
    x_test = mnist["x_test"]
    y_test = mnist["y_test"]

```

Note that the `x` data isn't compatible with the neural network system, since
it's in its original form of 28x28. This can be corrected:

```py
# reshape the training data
x_train = x_train.reshape(-1, 784).astype(np.float64) / 255
x_test = x_test.reshape(-1, 784).astype(np.float64) / 255

# one-hot encode the training labels
expected = np.eye(10)[y_train]
```

# Running the training

To run the neural network, set up the meta parameters

```py
import trainer

layers = [784, 128, 64, 10] # really whatever you like here
r = np.random.default_rng(37) # optional

nn = NeuralNetwork(layers, r)
```


Then, you do the training

```py
nn.learn(
  x_train,
  expected,
  mu=0.1,
  iterations=100,
  shuffle=True,
  sample_size=37,
  random_device=r
)
```

To time it, it may be preferrable to do the following:

```py
import time

f = labmda iterations, sample_size: lambda: nn.learn(
  x_train,
  expected,
  0.1,
  iterations,
  sample_size,
  r
)

def time_this(f):
  start = time.thread_time_ns()
  f()
  end = time.thread_time_ns()
  print(f"Process ended after {(end-start) / 10**6} ms")

time_this(f(10, 37))
```

To see if it's actually learning, you can test the accuracy:

```py
accuracy = labmda neural_network, x_test, y_test: np.mean([
  np.argmax(neural_network.regognize(x)) == y
  for x, y in zip(x_test, y_test)
])
```

