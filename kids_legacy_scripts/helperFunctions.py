import threepoint_py
import multiprocessing as mp
import numpy as np
from scipy.stats import qmc


import json

import os
import contextlib
import tqdm

def generate_lhs_samples(n_samples, param_ranges, baryon_param_ranges, deltaZs_ranges):
    """
    Generates Latin Hypercube Samples (LHS) for given parameters, ensuring that
    baryon_parameters is stored as a dictionary with named keys.

    :param n_samples: Number of sample sets to generate.
    :param param_ranges: Dictionary with min/max values for main parameters.
    :param baryon_param_ranges: Dictionary with min/max tuples for baryon parameters.
    :param deltaZs_ranges: List of (min, max) tuples for 6 deltaZs parameters.
    :return: List of parameter dictionaries.
    """
    
    # Number of parameters to sample
    n_params = len(param_ranges) + len(baryon_param_ranges) + len(deltaZs_ranges)

    # Generate LHS sample points
    sampler = qmc.LatinHypercube(d=n_params, seed=None)  # d = total parameters
    sample_points = sampler.random(n=n_samples)  # Generate n_samples points

    # Scale samples to the given min/max ranges
    scaled_samples = qmc.scale(sample_points, 
                               l_bounds=[param_ranges[key][0] for key in param_ranges] +
                                        [baryon_param_ranges[key][0] for key in baryon_param_ranges] +
                                        [dz[0] for dz in deltaZs_ranges],
                               u_bounds=[param_ranges[key][1] for key in param_ranges] +
                                        [baryon_param_ranges[key][1] for key in baryon_param_ranges] +
                                        [dz[1] for dz in deltaZs_ranges])

    # Convert to a list of dictionaries
    param_list = []
    for i in range(n_samples):
        sample = scaled_samples[i]

        # Extract main cosmological parameters
        param_dict = {key: sample[j] for j, key in enumerate(param_ranges)}

        # Extract baryon parameters as a dictionary
        start = len(param_ranges)
        end = start + len(baryon_param_ranges)
        param_dict["baryon_parameters"] = {
            key: sample[j] for j, key in zip(range(start, end), baryon_param_ranges)
        }

        # Extract deltaZs parameters as a list
        param_dict["deltaZs"] = sample[end:].tolist()

        param_list.append(param_dict)

    return param_list


def write_lhs_to_file(param_list, filename="lhs_samples.json"):
    """
    Saves the Latin Hypercube Samples to a JSON file.

    :param param_list: List of dictionaries containing parameter sets.
    :param filename: Name of the output file (default: 'lhs_samples.json').
    """
    with open(filename, "w") as f:
        json.dump(param_list, f, indent=4)

    print(f"Saved {len(param_list)} samples to {filename}.")

def load_lhs_from_file(filename="lhs_samples.json"):
    """
    Loads Latin Hypercube Samples from a JSON file.

    :param filename: Name of the JSON file to load.
    :return: List of parameter dictionaries.
    """
    with open(filename, "r") as f:
        param_list = json.load(f)

    print(f"Loaded {len(param_list)} samples from {filename}.")
    return param_list


def getMap3(parameter_dict: dict, nzs: list, baryon_dict: dict, baryonify=True, zmax=1.5, thetas=[2,4,8,16,32]):


    cosmo=threepoint_py.cosmology_numba(
        h=parameter_dict['h'],
        sigma8=parameter_dict['sigma8'],
        OmB=parameter_dict['OmB'],
        OmC=parameter_dict['OmC'],
        nS=parameter_dict['nS'],
        w=-1,
        OmL=1-parameter_dict['OmC']-parameter_dict['OmB'],
        A_IA=parameter_dict['A_IA'],
        baryon_dict=baryon_dict,
        baryon_parameters=parameter_dict['baryon_parameters'],
            )
    deltaZs=parameter_dict['deltaZs']
    cosmo.baryonify=baryonify

    lim=threepoint_py.limber(cosmo, nzs, deltaZs=deltaZs)

    apStat=threepoint_py.apertureStatistics(lim, precomputeBispectra=True, 
                                            precomputePowerspectra=False, z_points=100, nell=32, ell_max=10000, nphi=32)


    Map3=[]
    Ntomo=len(nzs)

    for i in range(Ntomo):
        for j in range(i, Ntomo):
            for k in range(j, Ntomo):
                for theta in thetas:
                    theta_rad=np.deg2rad(theta/60)
                    Map3.append(apStat.Map3(theta_rad, theta_rad, theta_rad, i,j, k))

    return Map3



# Define the wrapper function at the global scope
def getMap3_wrapper(args):
    """ Wrapper function to unpack arguments and call getMap3, while suppressing output. """
    parameter_dict, nzs, baryon_dict, baryonify, zmax, thetas = args

    # Suppress function prints & errors
    with open(os.devnull, 'w') as fnull, contextlib.redirect_stdout(fnull), contextlib.redirect_stderr(fnull):
        return getMap3(parameter_dict, nzs, baryon_dict, baryonify, zmax, thetas)

def parallel_getMap3(parameter_list, nzs, baryon_dict, baryonify=True, zmax=1.5, thetas=[2, 4, 8, 16, 32]):
    """ Runs getMap3 in parallel for multiple parameter sets with a progress bar and suppressed output. """

    # Create a list of tuples to pass multiple arguments
    args_list = [(params, nzs, baryon_dict, baryonify, zmax, thetas) for params in parameter_list]

    # Use multiprocessing Pool
    with mp.Pool(processes=mp.cpu_count()) as pool:
        results = list(tqdm.tqdm(pool.imap(getMap3_wrapper, args_list), total=len(args_list), desc="Computing Map3", ncols=80))

    return results  # This will be a list of Map3 results for each parameter set