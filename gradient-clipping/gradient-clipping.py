import numpy as np

def clip_gradients(g: list, max_norm: float) -> np.ndarray:
    """
    Returns a NumPy array with the same shape as g.
    """
    # Write code here
    g = np.array(g)
    norm = np.sqrt(np.sum(np.square(g)))
    if norm <= max_norm:
        return g
    return g*max_norm/norm