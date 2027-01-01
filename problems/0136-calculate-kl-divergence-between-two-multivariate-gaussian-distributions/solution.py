import torch

def multivariate_kl_divergence(mu_p: torch.Tensor, Cov_p: torch.Tensor, mu_q: torch.Tensor, Cov_q: torch.Tensor) -> float:
    """
    Computes the KL divergence between two multivariate Gaussian distributions.
    
    Parameters:
    mu_p: mean vector of the first distribution
    Cov_p: covariance matrix of the first distribution
    mu_q: mean vector of the second distribution
    Cov_q: covariance matrix of the second distribution

    Returns:
    KL divergence as a float
    """
    # Your code here
    mu_p = mu_p.to(torch.float64)
    Cov_p = Cov_p.to(torch.float64)
    mu_q = mu_q.to(torch.float64)
    Cov_q = Cov_q.to(torch.float64)

    k = mu_p.shape[0]

    diff = mu_p - mu_q
    inv_Cov_q = torch.linalg.inv(Cov_q)

    log_det_term = torch.log(torch.linalg.det(Cov_q)/torch.linalg.det(Cov_p))
    quad_term = diff @ inv_Cov_q @ diff
    trace_term = torch.trace(inv_Cov_q@Cov_p)


    kl = 0.5 * (log_det_term + quad_term + trace_term - k)

    return kl.item()


