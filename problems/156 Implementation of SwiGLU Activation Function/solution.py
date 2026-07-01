import numpy as np

def SwiGLU(x: np.ndarray) -> np.ndarray:
    """
    Args:
        x: np.ndarray of shape (batch_size, 2d)
    Returns:
        np.ndarray of shape (batch_size, d)
    """
    # Your code here
    x1, x2 = np.split(x, 2, axis=-1)

    sigmoid = 1 / (1 + np.exp(-x2))

    swish = x2 * sigmoid

    output = x1 * swish

    return np.round(output, 4)


print(np.round(SwiGLU(np.zeros((1, 4))), 4))