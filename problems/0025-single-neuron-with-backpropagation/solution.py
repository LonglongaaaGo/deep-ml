import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    # Your code here
    mse_loss = nn.MSELoss()
    weights = initial_weights.detach().clone().requires_grad_(True)
    bias = torch.tensor(initial_bias,dtype = torch.float32, requires_grad=True)
    updated_weights = []
    updated_bias = []
    mse_values = []
    for i in range(epochs):
        logits = features @ weights + bias
        probs = torch.sigmoid(logits)
        loss = mse_loss(probs,labels)

        loss.backward()
        mse_values.append(loss.item())

        with torch.no_grad():
            weights -= learning_rate* weights.grad
            bias -= learning_rate*bias.grad

            weights.grad.zero_()
            bias.grad.zero_()

    updated_weights = [w for w in weights.tolist()]
    updated_bias = [bias.item()]


    return updated_weights, updated_bias,mse_values