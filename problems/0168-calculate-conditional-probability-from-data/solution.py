def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    # Your code here

    denomiator = 0
    numerator = 0
    for (x_,y_) in data:
      if x_ == x:
        denomiator+=1
        if y_ == y:
            numerator+=1  
    out = numerator/denomiator if denomiator>0 else 0.0
    return round(out,4)
      