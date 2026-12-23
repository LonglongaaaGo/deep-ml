import torch

def lu_decomposition(A) -> tuple:
    """
    Perform LU decomposition on a square matrix using PyTorch's built-in LU decomposition.
    
    Args:
        A: Square matrix as a list of lists or torch.Tensor
    
    Returns:
        tuple: (L, U) where L is lower triangular with 1s on diagonal,
               U is upper triangular, and A = L @ U
    """
    # Your code here
    A = torch.tensor(A,dtype=torch.float64)
    n = A.shape[0]
    L = torch.eye(n,dtype = A.dtype)
    U = torch.zeros((n,n),dtype = A.dtype)

    for i in range(n):
        for j in range(n):
            if j>=i:
                U[i,j] = A[i,j] - L[i,:i] @ U[:i,j]

            if j>i:
                L[j,i] = 1/U[i,i]*(A[j,i] - L[j,:i]@U[:i,i])

    return L,U

