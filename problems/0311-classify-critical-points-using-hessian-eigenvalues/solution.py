import torch

def classify_critical_point(hessian: torch.Tensor, tol: float = 1e-10):
    """
    Classify a critical point using Hessian eigenvalues.
    
    Args:
        hessian: A symmetric n x n torch.Tensor representing the Hessian matrix.
        tol: Tolerance for determining if an eigenvalue is effectively zero.
    
    Returns:
        -1 if all eigenvalues are strictly positive (local minimum)
        +1 if all eigenvalues are strictly negative (local maximum)
         0 if eigenvalues have mixed signs (saddle point)
        None if any eigenvalue is approximately zero (inconclusive)
    """
    hessian = hessian.to(dtype = torch.float64)
    eigvals = torch.linalg.eigvalsh(hessian)

    if torch.all(eigvals>tol):
        return -1
    elif torch.all(eigvals<-tol):
        return 1
    elif torch.any(torch.abs(eigvals) <= tol):
        return None
    return 0






