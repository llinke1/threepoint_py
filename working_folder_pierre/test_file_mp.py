import multiprocessing as mp
from numba import njit
import numpy as np

# Example function that operates on an array
@njit(fastmath=True)
def compute(arr):
    """
    Takes an array as input and performs a computation.
    
    Parameters:
    arr (np.array): Input array
    
    Returns:
    float: Some computed result from the array
    """
    x, y, z = arr  # Unpack the array into variables (or perform any operation on the full array)
    return x * x + y * z  # Example operation

if __name__ == "__main__":
    # Required for Windows/macOS to prevent the RuntimeError
    mp.freeze_support()

    # List of inputs (arrays) for each set of parameters
    inputs = np.array([np.array([1, 2, 3]), np.array([2, 3, 4]), np.array([3, 4, 5]), np.array([4, 5, 6]), np.array([5, 6, 7])])

    # Create a pool with the number of available CPU cores
    with mp.Pool(processes=mp.cpu_count()) as pool:
        # Use pool.map() to apply the 'compute' function to each array in 'inputs'
        results = pool.map(compute, inputs)

    print(f"Computed results: {results}")