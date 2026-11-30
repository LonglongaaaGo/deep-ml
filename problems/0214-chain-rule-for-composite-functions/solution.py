import torch
import math
def compute_chain_rule_gradient(functions: list[str], x: float) -> float:
    """
    Compute derivative of composite functions using chain rule.
    
    Args:
        functions: List of function names (applied right to left)
                  Available: 'square', 'sin', 'exp', 'log'
        x: Point at which to evaluate derivative
    
    Returns:
        Derivative value at x
    
    Example:
        ['sin', 'square'] represents sin(x²)
        ['exp', 'sin', 'square'] represents exp(sin(x²))
    """
    # Your code here
    funcs = ['square', 'sin', 'exp', 'log']

    val_ = x
    grad = 1
    functions.reverse()
    for func in functions:
        if func == "square":
            grad = grad * 2 * val_
            val_ = val_**2
        elif func == "sin":
            grad = grad * math.cos(val_)
            val_ = math.sin(val_)

        elif  func == "exp":
            grad = grad * math.exp(val_)
            val_ = math.exp(val_)
        elif  func == "log":
            grad = grad * 1/val_  
            val_ = math.log(val_)
    return grad


