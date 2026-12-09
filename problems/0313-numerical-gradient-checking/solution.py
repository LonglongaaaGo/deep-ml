import torch
from typing import Callable, Tuple

@torch.no_grad()
def numerical_gradient_check(f: Callable, x: torch.Tensor, analytical_grad: torch.Tensor, epsilon: float = 1e-7) -> Tuple[torch.Tensor, float]:
    """
    Perform numerical gradient checking using centered finite differences.

    Args:
        f: A function that takes a torch.Tensor and returns a scalar
        x: torch.Tensor, the point at which to check gradient
        analytical_grad: torch.Tensor, the analytically computed gradient
        epsilon: float, small value for finite difference approximation

    Returns:
        tuple: (numerical_grad, relative_error)
    """
    x = x.to(dtype = torch.float64)
    n = x.shape[0]
    num_grad = torch.zeros_like(x,dtype=torch.float64)

    x_flat = x.reshape(-1)
    num_grad_flat = num_grad.reshape(-1)
    for i in range(n):
        e = torch.zeros_like(x_flat,dtype=torch.float64)
        e[i]+=1.0
        num_grad_flat[i] = (f(x_flat+e*epsilon) - f(x_flat-e*epsilon))/(2*epsilon)

    relative_error = torch.linalg.vector_norm(num_grad_flat - analytical_grad)/(torch.linalg.vector_norm(num_grad_flat) + torch.linalg.vector_norm(analytical_grad) + 1e-12)
    return num_grad,relative_error.item()


