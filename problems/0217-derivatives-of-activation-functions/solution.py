import torch

def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x
    using PyTorch autograd.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    # Your code here - use autograd!
    # Hint: Create tensors with requires_grad=True, apply activation, call .backward()

    out_dic = {}
    
    activations ={
        'sigmoid':torch.sigmoid,
        'tanh':torch.tanh,
        'relu':torch.relu
    }
    
    for name,fn in activations.items():

        x_tensor = torch.tensor(x,dtype = torch.float32,requires_grad=True)

        y = fn(x_tensor)

        y.backward()

        out_dic[name] = float(x_tensor.grad.item())
    
    return out_dic




