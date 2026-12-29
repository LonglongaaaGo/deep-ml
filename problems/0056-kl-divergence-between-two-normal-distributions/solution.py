import torch
import math

def kl_divergence_normal(mu_p, sigma_p, mu_q, sigma_q) -> torch.Tensor:
    """
    Compute the KL divergence between two normal distributions P and Q.
    
    Args:
        mu_p: Mean of distribution P
        sigma_p: Standard deviation of distribution P
        mu_q: Mean of distribution Q
        sigma_q: Standard deviation of distribution Q
    
    Returns:
        torch.Tensor: KL divergence KL(P || Q)
    """

    mu_p = torch.as_tensor(mu_p, dtype=torch.float64)
    sigma_p = torch.as_tensor(sigma_p, dtype=torch.float64)
    mu_q = torch.as_tensor(mu_q, dtype=torch.float64)
    sigma_q = torch.as_tensor(sigma_q, dtype=torch.float64)

    return torch.log(sigma_q/sigma_p) + (sigma_p**2 + (mu_p - mu_q)**2)/(2*sigma_q**2) - 0.5





