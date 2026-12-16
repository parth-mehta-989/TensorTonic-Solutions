import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    D= (rng.random(np.array(x).shape)>=p)/(1-p)

    activation  = np.multiply(x,D)

    return (activation, D)
    