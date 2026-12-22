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
    for j in range(n):
        v = A[:,j].clone()
        if j == 0:
            v_norm = torch.linalg.vector_norm(v)
        else:
    
            for i in range(j):
                R[i,j] = Q[:,i].T @ v
                v = v.clone() - R[i,j]* Q[:,i]
            v_norm = torch.linalg.vector_norm(v)
        R[j,j] = v_norm
        Q[:,j] = v/v_norm

    return Q,R





            
    




