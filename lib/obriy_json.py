"""JSON conversion for NumPy values in model configurations and records."""

import numpy as np

def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )

