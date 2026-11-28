import torch

def calculate_covariance_matrix(vectors) -> torch.Tensor:
    """
    Calculate the covariance matrix for given feature vectors using PyTorch.
    Input: 2D array-like of shape (n_features, n_observations).
    Returns a tensor of shape (n_features, n_features).
    """
    v_t = torch.as_tensor(vectors, dtype=torch.float64)
    m,n = v_t.shape

    v_centered = v_t - v_t.mean(dim=1, keepdim=True)


    # cov_ = torch.zeros((m,m),dtype=torch.float64)
    cov_ = v_centered @ v_centered.T / (n-1)
    # for row in range(m):
    #     for col in range(m):
            
    #         cov_[row][col] = v_centered[row] @ v_centered[col]/(n-1)
    return cov_

    

