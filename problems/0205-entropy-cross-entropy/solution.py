import torch

def entropy_and_cross_entropy(P: torch.Tensor, Q: torch.Tensor) -> tuple[float, float]:
    """
    Compute entropy of P and cross-entropy between P and Q.
    
    Args:
        P: True probability distribution (torch.Tensor)
        Q: Predicted probability distribution (torch.Tensor)
    
    Returns:
        Tuple of (entropy H(P), cross-entropy H(P,Q))
    """
    # Your code here
    eps = 1e-12
    
    P = P.to(dtype = torch.float64)
    Q = Q.to(dtype = torch.float64)

    H_p = - torch.sum(P * torch.log(P+eps)).item()
    H_p_q = - torch.sum(P * torch.log(Q+eps)).item()

    return (H_p,H_p_q)

    



