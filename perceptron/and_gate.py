
"""
Experiment 1: AND Gate using Single Layer Perceptron
"""

import numpy as np

# 1. Training dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([0, 0, 0, 1])

# 2. Initialize weights and bias
weights = np.zeros(2)
bias = 0.0

learning_rate = 0.1
epochs = 10

# 3. Activation function
def activation_function(value):
    return 1 if value >= 0 else 0

# 4. Train the perceptron
for epoch in range(epochs):

    for i in range(len(X)):

        weighted_sum = np.dot(X[i], weights) + bias

        prediction = activation_function(weighted_sum)

        error = y[i] - prediction

        weights = weights + learning_rate * error * X[i]
        bias = bias + learning_rate * error

    print(f"Epoch {epoch + 1}: Weights={weights}, Bias={bias}")

# 5. Test the model
print("\nAND GATE RESULTS")
print("----------------")

for i in range(len(X)):

    weighted_sum = np.dot(X[i], weights) + bias
    prediction = activation_function(weighted_sum)

    print(
        f"Input: {X[i]} | "
        f"Expected: {y[i]} | "
        f"Predicted: {prediction}"
    )