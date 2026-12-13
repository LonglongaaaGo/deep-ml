import math

def binomial_probability(n: int, k: int, p: float) -> float:
    """
    Calculate the probability of exactly k successes in n Bernoulli trials.
    
    Args:
        n: Total number of trials
        k: Number of successes
        p: Probability of success on each trial
    
    Returns:
        Probability of k successes
    """
    # Your code here
    c_n_k = math.comb(n,k)
    out = c_n_k * math.pow(p,k) * math.pow(1-p,n-k)
    
    return out
        
