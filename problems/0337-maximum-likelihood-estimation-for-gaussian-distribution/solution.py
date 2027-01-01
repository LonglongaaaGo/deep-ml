import torch

def gaussian_mle(data: torch.Tensor) -> tuple:
    """
    Compute Maximum Likelihood Estimates for Gaussian distribution parameters.
    
    Args:
        data: 1D torch.Tensor of observations
        
    Returns:
        Tuple of (mean_mle, variance_mle) as torch.Tensor scalars
    """
    # Your code here
    
    mu_ = torch.mean(data)
    sigma_2 = torch.mean(torch.pow(data - mu_,2))

    return mu_,sigma_2