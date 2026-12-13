def bayes_theorem(priors: list[float], likelihoods: list[float]) -> list[float]:
    """
    Calculate posterior probabilities using Bayes' Theorem.
    
    Args:
        priors: Prior probabilities P(H_i) for each hypothesis
        likelihoods: Likelihoods P(E|H_i) for each hypothesis
        
    Returns:
        Posterior probabilities P(H_i|E) for each hypothesis
    """

    numerators = []
    denomaitor = 0
    for prior,like in zip(priors,likelihoods):
        denomaitor+=prior*like
        numerators.append(prior*like)

    if denomaitor ==0: return 0.0
    out = [i/denomaitor for i in numerators]

    return out




    