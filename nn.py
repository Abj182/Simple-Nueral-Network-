import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Dataset: XOR
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

# Random weights, zero biases
np.random.seed(1)
W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

learning_rate = 1.0

for epoch in range(10001):
    # Forward pass (all 4 examples at once)
    hidden = sigmoid(X @ W1 + b1)
    out = sigmoid(hidden @ W2 + b2)
    loss = np.mean((out - y) ** 2)

    # Backward pass (backpropagation)
    d_out = 2 * (out - y) / len(X) * out * (1 - out)
    dW2 = hidden.T @ d_out
    db2 = d_out.sum(axis=0, keepdims=True)

    d_hidden = (d_out @ W2.T) * hidden * (1 - hidden)
    dW1 = X.T @ d_hidden
    db1 = d_hidden.sum(axis=0, keepdims=True)

    # Gradient descent update
    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1
    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 1000 == 0:
        print(epoch, "loss:", loss)

print("predictions:")
print(np.round(out, 3))
