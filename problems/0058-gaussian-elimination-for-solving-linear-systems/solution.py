import torch

def gaussian_elimination(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Solves the system Ax = b using Gaussian Elimination with partial pivoting.

    :param A: Coefficient matrix (torch.Tensor)
    :param b: Right-hand side vector (torch.Tensor)
    :return: Solution vector x (torch.Tensor)
    """
    A = A.to(dtype = torch.float64)
    b = b.unsqueeze(1).to(dtype = torch.float64)
    mat = torch.cat([A,b],dim = 1)
    m,n = mat.shape
    eps = 1e-9
    rank = 0

    for col in range(n-1):
        if rank>=m: break
        vals = mat[rank:,col]
        idx = torch.argmax(torch.abs(vals)).item()
        pivot_idx = rank + idx
        if pivot_idx !=rank:
            mat[[rank,pivot_idx]] = mat[[pivot_idx,rank]].clone()
        
        high_val = mat[rank,col]
        if abs(high_val) < eps: continue

        if rank+1<m:
            factors = mat[rank+1:,col]/high_val
            mat[rank+1:,col:] = mat[rank+1:,col:] - factors.unsqueeze(1)* mat[rank,col:].clone()
        rank+=1

    if rank<m:
        raise ValueError("Singular matrix: no unique solution")

    out = torch.zeros(m,dtype=mat.dtype,device = mat.device)
    for row in range(rank-1,-1,-1):
        sum_ = mat[row,row+1:m] @ out[row+1:]
        out[row] = (mat[row,n-1] - sum_)/mat[row,row]

    # out_list = []
    # for row in range(rank-1,-1,-1):
    #     b = mat[row,n-1]
    #     sum_ = 0
    #     if row+1<n:
    #         sum_ = torch.sum(mat[row,row+1:n-1])
    #     b = b - sum_   
    #     a = mat[row,row]
    #     factor = b/a
    #     out_list.append(factor)
    #     mat[:row,row] = mat[:row,row]*factor
    # out_list.reverse()
    # out = torch.as_tensor(out_list,dtype=torch.float64,device=A.device)
    
    return out