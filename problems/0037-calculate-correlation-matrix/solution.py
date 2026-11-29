import torch
from typing import Optional, Union

def calculate_correlation_matrix(
    X: Union[torch.Tensor, list, "np.ndarray"],
    Y: Optional[Union[torch.Tensor, list, "np.ndarray"]] = None
) -> torch.Tensor:
    """
    Compute the correlation matrix of X (and optionally Y) using PyTorch.
    If Y is None, returns the correlation matrix of X with itself.
    """
    
    X = torch.as_tensor(X,dtype= torch.float32)
    if Y is not None: Y = torch.as_tensor(Y,dtype= torch.float32)

    def convariance(a,b):
        m,n = a.shape

        a_center = a - torch.mean(a,keepdim=True,dim=0)
        b_center = b - torch.mean(b,keepdim=True,dim=0)

        cov= a_center.T @ b_center / (m-1)
        return cov
    
    def std(x):
        m,n = x.shape
        mean_ = torch.mean(x,dim = 0,keepdim=True)
        varinace = torch.sum(torch.pow(x - mean_,2),dim=0)/(m-1)
        std_ = torch.sqrt(varinace)
        return std_

    if Y is not None:
        cov = convariance(X,Y)

        std_x = std(X)
        std_y = std(Y)
        out = cov/(std_x.unsqueeze(1) @ std_y.unsqueeze(0))

    else:
        std_x = std(X)
        cov = convariance(X,X)
        out = cov/(std_x.unsqueeze(1) * std_x.unsqueeze(0))

    return out






    






