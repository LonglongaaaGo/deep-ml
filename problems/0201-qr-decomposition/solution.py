import torch

def qr_decomposition(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Perform QR decomposition using Gram-Schmidt process.
    
    Args:
        A: An m x n matrix as torch.Tensor
    
    Returns:
        Tuple of (Q, R) where Q is orthogonal and R is upper triangular
    """
    m,n = A.shape
    Q = torch.zeros((m,n),dtype=A.dtype,device =A.device)
    R = torch.zeros((n,n),dtype=A.dtype,device =A.device)
    for i in range(n):
        v = A[:,i].clone()
        if i == 0:
            v_norm = torch.linalg.vector_norm(v)
        else:
            R[i-1,i] = Q[:,i-1].T @ v
            v = v.clone() - R[i-1,i]* Q[:,i-1]
            v_norm = torch.linalg.vector_norm(v)
        R[i,i] = v_norm
        Q[:,i] = v/v_norm

    return Q,R





            
    




