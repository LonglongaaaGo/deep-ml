import torch

def check_positive_definite(matrix: list) -> dict:
    """
    Check if a matrix is positive definite and compute its eigenvalues using PyTorch.
    
    Args:
        matrix: A 2D list representing a square matrix
        
    Returns:
        dict with 'is_positive_definite' (bool) and 'eigenvalues' (list of floats sorted ascending)
    """
    # Your code here
    eps = 1e-10
    A = torch.as_tensor(matrix,dtype=torch.float64)
    #
    is_symmetric = torch.allclose(A.T,A,atol=eps)
    if not is_symmetric:
        eigvals = torch.linalg.eigvals(A).real
        eigenvalues = [round(val,4) for val in sorted(eigvals.tolist())]
        return {
            "is_positive_definite": False,
            "eigenvalues": eigenvalues
        }
    #
    eigvals = torch.linalg.eigvalsh(A)
    is_positive_definite = bool(torch.all(eigvals>eps))
    eigenvalues = [round(val,4) for val in sorted(eigvals.tolist())]
    return {
        "is_positive_definite": is_positive_definite,
        "eigenvalues": eigenvalues
    }
