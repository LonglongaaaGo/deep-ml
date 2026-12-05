import torch

def jacobian_matrix(f, x: list[float], h: float = 1e-5) -> torch.Tensor:
    """
    Compute the Jacobian matrix using numerical differentiation.
    
    Args:
        f: Function that takes a list and returns a list
        x: Point at which to evaluate the Jacobian
        h: Step size for finite differences
    
    Returns:
        Jacobian matrix as torch.Tensor
    """
    out = f(x)
    m = len(out)
    n = len(x)
    Ja = torch.zeros((m,n),dtype = torch.float64)
    for i in range(len(x)):
        y1,y2 = x.copy(),x.copy()
        y1[i] = y1[i]+h
        y2[i] = y2[i]-h

        out1 = f(y1)
        out2 = f(y2)
        out1 = torch.tensor(out1,dtype = torch.float64)
        out2 = torch.tensor(out2,dtype = torch.float64)

        Ja[:,i] = (out1 - out2)/(2*h)

    return Ja


