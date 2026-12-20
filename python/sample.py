import numpy as np

r = np.random.default_rng(42)
relu = lambda x: np.maximum(0, x)
drelu = lambda x: (x > 0).astype(float)
def softmax(z):
    e = np.exp(z - np.max(z))
    return e / np.sum(e) 
def loss(expected, actual):
    return -np.sum(expected * np.log(actual))


input_len = 784
output_len = 10

mu = 0.01 # learning rate
iterations = 3

layers = [
    input_len,
    # input_len//2,
    # input_len//3,
    # input_len//4,
    128,
    64,
    output_len
]

# make weights
weights = {
    i: r.normal(
        0,
        np.sqrt(2 / layers[i - 1]),
        (layers[i], layers[i - 1])
    )
    for i in range(1, len(layers))
}

# bias vectors
bias = {
    i: np.zeros(layers[i])
    for i in range(1, len(layers))
}
    
# perform the maths

x = r.random(input_len)
y = np.zeros(10)
y[7] = 1

for iteration in range(iterations):
    
    # perform the matrix maths, find current result of the weights
    t = {0: x} # the intermediate activations

    for i in range(1, len(layers) - 1):
        z_i = weights[i] @ t[i - 1] + bias[i] 
        t[i] = relu(z_i)

    # final result
    l = len(layers) - 1
    z = weights[l] @ t[l - 1] + bias[l]

    # do the stuffs to back-propogate and update weights
    # bound
    o = softmax(z)

    # go backwards to find how much each layer influences the next
    dz = o - y
    dW = dict()
    db = dict()

    for i in range(len(layers) - 1, 0, -1):
        # find the influences
        dW[i] = np.outer(dz, t[i - 1])
        db[i] = dz.copy()

        # find the next layer
        if i > 1: # prevent excess computation
            dt = weights[i].T @ dz
            dz = dt * drelu(t[i - 1])

    # go forwards to adjust each layer
    for i in range(1, len(layers)):
        weights[i] -= mu * dW[i]
        bias[i] -= mu * db[i]

    # is it working ???
    print(
f"""
=== ITERATION {iteration}
Loss = {loss(y, o):.6f}
activation of 7 = {o[7]:.6f}
"""
    )
