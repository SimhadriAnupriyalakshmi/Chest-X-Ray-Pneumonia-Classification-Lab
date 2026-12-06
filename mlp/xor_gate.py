
"""
Experiment 3: XOR Gate using Multi-Layer Perceptron (MLP)
"""

import torch
import torch.nn as nn

# 1. XOR training dataset
X = torch.tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
])

y = torch.tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0]
])

# 2. Define MLP model
class XOR_MLP(nn.Module):

    def __init__(self):
        super(XOR_MLP, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 4),
            nn.Tanh(),
            nn.Linear(4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

# 3. Initialize model
torch.manual_seed(42)

model = XOR_MLP()

# 4. Define loss and optimizer
criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.05
)

# 5. Train the model
epochs = 5000

for epoch in range(epochs):

    outputs = model(X)

    loss = criterion(outputs, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 1000 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.6f}"
        )

# 6. Test the model
print("\nXOR GATE RESULTS")
print("----------------")

with torch.no_grad():

    predictions = model(X)

    for i in range(len(X)):

        predicted_value = (
            1 if predictions[i].item() >= 0.5 else 0
        )

        print(
            f"Input: {X[i].tolist()} | "
            f"Expected: {int(y[i].item())} | "
            f"Predicted: {predicted_value}"
        )
