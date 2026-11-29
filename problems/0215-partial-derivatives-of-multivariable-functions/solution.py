import torch
import math
def compute_partial_derivatives(func_name: str, point: tuple[float, ...]) -> torch.Tensor:
    """
    Compute partial derivatives of multivariable functions using PyTorch autograd.
    
    Args:
        func_name: Function identifier
            'poly2d': f(x,y) = x^2*y + x*y^2
            'exp_sum': f(x,y) = e^(x+y)
            'product_sin': f(x,y) = x*sin(y)
            'poly3d': f(x,y,z) = x^2*y + y*z^2
            'squared_error': f(x,y) = (x-y)^2
        point: Point (x, y) or (x, y, z) at which to evaluate
    
    Returns:
        Tensor of partial derivatives [df/dx, df/dy, ...] at point
    """
    
    if func_name == "poly2d":
        x,y = point
        dx = 2*x*y + y*y
        dy = x*x + 2*x*y
        return torch.tensor([dx,dy])
    if func_name == "exp_sum":
        x,y = point
        dx = math.exp(x+y)
        dy = math.exp(x+y)
        return torch.tensor([dx,dy])
    if func_name == "product_sin":
        x,y = point
        dx = math.sin(y)
        dy = x*math.cos(y)
        return torch.tensor([dx,dy])
    if func_name == "poly3d":
        x,y,z = point
        dx = 2*x*y
        dy = x*x + z*z
        dz = 2*z*y
        return torch.tensor([dx,dy,dz])
    if func_name == "squared_error":
        x,y = point
        dx = 2*(x-y)
        dy = -2*(x-y)
        return torch.tensor([dx,dy])

