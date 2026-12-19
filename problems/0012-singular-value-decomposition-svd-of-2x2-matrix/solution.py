import torch

def svd_2x2_singular_values(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute SVD of a 2x2 matrix using one Jacobi rotation.
    
    Args:
        A: A 2x2 torch tensor
    
    Returns:
        Tuple (U, S, Vt) where A ≈ U @ diag(S) @ Vt
    """
    # Your code here

    B = A.T @ A
    b11, b12, b22 = B[0,0],B[0,1],B[1,1]

    if torch.isclose(b11,b22):
        theta = torch.tensor(torch.pi/4,dtype= A.dtype, device= A.device)
    else:
        theta = 0.5 * torch.atan2(2*b12,b11-b22)

    c= torch.cos(theta)
    s = torch.sin(theta)
    V = torch.stack([
        torch.stack([c,-s]),
        torch.stack([s,c])
    ])

    D = V.T @B @ V
    S = torch.sqrt(torch.clamp(torch.diag(D),min = 0.0))
    if S[0] < S[1]:
        S = S.flip(0)
        V = V.flip(1)

    U = torch.zeros_like(A)
    eps = 1e-12
    if S[0] > eps:
        U[:,0] = (A @ V[:,0]) / S[0]
        if S[1]> eps:
            U[:,1] = (A @ V[:,1]) /S[1]

        else:
            U[:,1] = torch.stack([-U[1,0], U [0,0]])
    else:
        U = torch.eye(2,dtype = A.dtype, device = A.device)
    Vt = V.T

    return U,S,Vt
