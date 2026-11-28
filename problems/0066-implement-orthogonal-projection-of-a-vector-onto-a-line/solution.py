import torch

def orthogonal_projection(v: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """
    Compute the orthogonal projection of vector v onto line L using PyTorch.

    :param v: The vector to be projected (torch.Tensor)
    :param L: The line vector defining the direction of projection (torch.Tensor)
    :return: torch.Tensor representing the projection of v onto L, rounded to 3 decimal places
    """
    v = v.to(torch.float64)
    L = L.to(torch.float64)
    demon =  (L@ L)
    if demon == 0:
        raise ValueError(" the direction vector cannot be zero vector")

    out =  (v @ L) / demon * L

    return torch.round(out,decimals=3)
