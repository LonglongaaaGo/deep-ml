import torch

def calculate_eigenvalues(matrix: torch.Tensor) -> torch.Tensor:
    """
    Compute eigenvalues of a 2x2 matrix using PyTorch.
    Input: 2x2 tensor; Output: 1-D tensor with the two eigenvalues in descending order (highest to lowest).
    """
    # Your implementation here
    
    matrix = torch.as_tensor(matrix,dtype = torch.float32)

    trace = matrix[0,0] + matrix[1,1]
    det_ = matrix[0,0]* matrix[1,1] - matrix[0,1]*matrix[1,0]

    sqrt_ = torch.sqrt(trace**2 - 4 *det_)
    ans1 = (trace + sqrt_)/2
    ans2 = (trace - sqrt_)/2

    return torch.tensor([ans1,ans2],dtype=matrix.dtype)


