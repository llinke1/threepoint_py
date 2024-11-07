# Third-party imports
import numpy as np
import os
import re

import pickle
from scipy.interpolate import CubicSpline

def derivative_from_samples(x:float, xs:np.array, fs:np.array) -> float:
    '''
    Calculates the derivative of the function f(x) which is sampled as fs at values xs
    Approximates the function as quadratic using the samples and Legendre polynomials
    Args:
        x: Point at which to calculate the derivative
        xs: Sample locations
        fs: Value of function at sample locations
    '''
    from scipy.interpolate import lagrange
    ix, _ = find_closest_index_value(x, xs)
    if ix == 0:
        imin, imax = (0, 1) if x < xs[0] else (0, 2) # Tuple braces seem to be necessarry here
    elif ix == len(xs)-1:
        nx = len(xs)
        imin, imax = (nx-2, nx-1) if x > xs[-1] else (nx-3, nx-1) # Tuple braces seem to be necessarry here
    else:
        imin, imax = ix-1, ix+1
    poly = lagrange(xs[imin:imax+1], fs[imin:imax+1])
    return poly.deriv()(x)


def logspace(xmin:float, xmax:float, nx:int) -> np.ndarray:
    '''
    Return a logarithmically spaced range of numbers
    '''
    return np.logspace(np.log10(xmin), np.log10(xmax), nx)


def find_closest_index_value(x:float, xs:np.array) -> tuple:
    '''
    Find the index, value pair of the closest values in array 'arr' to value 'x'
    '''
    idx = (np.abs(xs-x)).argmin()
    return idx, xs[idx]


def is_array_monotonic(x:np.array) -> bool:
    '''
    Returns True iff the array contains monotonically increasing values
    '''
    return np.all(np.diff(x) > 0.)


def is_array_linear(x:np.array, atol=1e-8) -> bool:
    '''
    Returns True iff the array is linearly spaced
    '''
    return np.isclose(np.all(np.diff(x)-np.diff(x)[0]), 0., atol=atol)



def readTableFile(filename):
    """
    Reads a multi-column file and returns a dictionary with the first column as keys
    and the remaining columns as numpy array values. Important: We are storing the values as longdouble for the adequate precision!
    
    Parameters:
    - filename (str): The path to the file to read.
    
    Returns:
    - dict: A dictionary where keys are from the first column and values are numpy arrays of remaining columns.
    """
    data_dict = {}

    if not os.path.exists(filename):
        raise FileExistsError(f"{filename} does not exist!")
    
    with open(filename, 'r') as file:
        for line in file:
            # Split by any whitespace (tab or space)
            columns = re.split(r'\s+', line.strip())
            # Ensure there are at least two values (key + at least one value)
            if len(columns) >= 2:
                key = int(columns[0])
                values = np.array(list(map(np.longdouble, columns[1:])))
                data_dict[key] = values
            else:
                # Optionally, log or print a message about the skipped line
                print(f"Skipping line due to incorrect format: {line.strip()}")
                
    return data_dict






def save_splines(splines_dict, filename):
    """
    Save a dictionary of CubicSpline objects to a file.
    
    Parameters:
    - splines_dict (dict): Dictionary where each value is a CubicSpline object.
    - filename (str): The file path to save the data to.
    """
    # Prepare a dictionary to store serializable data
    serializable_dict = {}
    for key, spline in splines_dict.items():
        # Store x and y values, which is enough to reconstruct the spline
        serializable_dict[key] = {
            'x': spline.x,
            'y': spline(spline.x),  # Evaluating spline at its knots to get y values
        }
    
    # Save the dictionary to a file
    with open(filename, 'wb') as file:
        pickle.dump(serializable_dict, file)


def load_splines(filename):
    """
    Load a dictionary of CubicSpline objects from a file.
    
    Parameters:
    - filename (str): The file path to load the data from.
    
    Returns:
    - dict: Dictionary where each value is a restored CubicSpline object.
    """
    with open(filename, 'rb') as file:
        data = pickle.load(file)
    
    # Reconstruct the splines from the stored data
    splines_dict = {}
    for key, spline_data in data.items():
        splines_dict[key] = CubicSpline(
            x=spline_data['x'],
            y=spline_data['y']
        )
    
    return splines_dict

