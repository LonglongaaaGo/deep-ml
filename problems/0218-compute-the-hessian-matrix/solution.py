import torch
from typing import Callable

def compute_hessian(f: Callable[[torch.Tensor], torch.Tensor], point: torch.Tensor) -> torch.Tensor:
    """
    Compute the Hessian matrix using PyTorch autograd.
    
    Args:
        f: A scalar function that takes a tensor and returns a scalar tensor
        point: The point at which to compute the Hessian
        
    Returns:
        The Hessian matrix as a tensor
    """
    # Your code here - use torch.autograd.functional.hessian or manual double backward
    # method 1
    # n = point.shape[0]
    # H = torch.zeros((n,n),dtype = torch.float64)
    
    # eps = 1e-4
    # for i in range(n):
    #     for j in range(n):
    #         p1 = torch.zeros_like(point,dtype = torch.float64)
    #         p2 = torch.zeros_like(point,dtype = torch.float64)
    #         p3 = torch.zeros_like(point,dtype = torch.float64)
    #         p4 = torch.zeros_like(point,dtype = torch.float64)
    #         x = point
    #         if i!=j:
    #             p1[i] = p1[i] + eps
    #             p1[j] = p1[j] + eps

    #             p2[i] = p2[i] + eps
    #             p2[j] = p2[j] - eps

    #             p3[i] = p3[i] - eps
    #             p3[j] = p3[j] + eps

    #             p4[i] = p4[i] - eps
    #             p4[j] = p4[j] - eps
    #             H[i,j] = (f(x+p1) - f(x+p2) - f(x+p3) + f(x+p4))/(4*eps**2)
    #         else:
    #             p1[i] = p1[i] + eps

    #             p3[i] = p3[i] - eps

    #             H[i,j] = (f(x+p1) - 2*f(x) + f(x+p3))/(eps**2)

    # return H

    # method 2
    # return torch.autograd.functional.hessian(f,point)

    # method 3
    x = point.detach().clone().requires_grad_(True)
    y = f(x)

    grad1 = torch.autograd.grad(y,x,create_graph= True)[0]
    n = x.shape[0]
    H = torch.zeros((n,n), dtype = x.dtype,device = x.device)   

    for i  in range(n):
        grad2 = torch.autograd.grad(grad1[i],x, retain_graph=(i<n-1))[0]
        H[i] = grad2
    return H






