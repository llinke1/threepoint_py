from helperFunctions import generate_lhs_samples, write_lhs_to_file
import numpy as np

# Number of samples to generate
n_samples = 24

# Define main cosmological parameter ranges (min, max)
param_ranges = {
    'h': (0.6, 0.75),
    'sigma8': (0.7300666536240268, 0.8999825383034264),
    'OmB': (0.04000982924130305, 0.059994733919925755),
    'OmC': (0.23008603805291986-0.04000982924130305, 0.39969071100893877-0.059994733919925755),
    'nS': (0.9, 1.0),
    'A_IA': (-1.5, 1.5)
}

# Define baryon parameter ranges (min, max) as a dictionary
baryon_param_ranges = {
    'M1_z0_cen': (9.000497821926116, 12.997892823056496),
    'M_c': (10.009180624129629, 15.99716430647626),
    'beta': (-0.9967784660541272, 0.6992383181501483),
    'eta': (-0.6977833279473113, 0.1991947243758576),
    'theta_inn': (-1.9998000600318366, -0.00020501523840121827),
    'theta_out': (0, 0.42),
    'M_inn': (9, 13.5)
}

# Define deltaZs parameter ranges (min, max) for 6 parameters
deltaZs_ranges = [
    (0.05, 0.2),
    (0.05, 0.2),
    (0.05, 0.2),
    (0.05, 0.2),
    (0.05, 0.2),
    (0.05, 0.2)
]



# Generate the Latin Hypercube Samples
param_list = generate_lhs_samples(n_samples, param_ranges, baryon_param_ranges, deltaZs_ranges)



write_lhs_to_file(param_list)