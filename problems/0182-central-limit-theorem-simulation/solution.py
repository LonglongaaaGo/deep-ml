import numpy as np
import math

def simulate_clt(distribution: str, n: int, runs: int = 10000, seed: int = 42) -> dict:
    """
    Simulate the Central Limit Theorem.

    Args:
        distribution (str): The distribution to sample from ('uniform', 'exponential', 'bernoulli').
        n (int): Sample size.
        runs (int): Number of repeated experiments.
        seed (int): Random seed for reproducibility.

    Returns:
        dict: {'mean': float, 'std': float} of the standardized sample means.
    """
    np.random.seed(seed)

    if distribution == "uniform":
        samples = np.random.uniform(0,1,size=(runs,n))
        mu, sigma = 0.5, math.sqrt(1 / 12)

    elif distribution == "exponential":
        samples = np.random.exponential(1.0,size=(runs,n))
        mu, sigma = 1.0, 1.0
    elif distribution == "bernoulli":
        samples = (np.random.rand(runs, n) < 0.3).astype(float)
        mu, sigma = 0.3, math.sqrt(0.3*0.7)

    sample_mean = np.mean(samples,axis=1)
    mean = np.mean(samples)
    variance = np.var(samples)
    Z = (sample_mean - mu)/(sigma/math.sqrt(n))

    return {'mean': float(np.mean(Z)), 'std': float(np.std(Z))}






