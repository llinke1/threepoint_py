from helperFunctions import load_lhs_from_file, parallel_getMap3

import numpy as np
import os


# THIS NEEDS TO BE REPLACED BY THE ACTUAL N(Z)!!!
# Setting up redshift distribution n(z) - just a Gaussian around z=1
z=np.linspace(0.001, 1.5, 256)
z_low=z[:-1]
z_high=z[1:]
z_mid=0.5*(z_low+z_high)

nz=np.exp(-(z_mid-1)**2/0.2**2)
nzs=[[z_low, z_high, nz],[z_low, z_high, nz]] # Array with n(zs) for all tomographic bins


emulatorpath=os.path.abspath('../emulators/') # Path to trained emulators

baryon_dict = { # Dictionary with baryonification settings
        'files': {     # Files for emulators
                'powerspectrum_emulator_file':f'{emulatorpath}/powerspectra_bcm_emu_folded',
                'bispectrum_emulator_file':f'{emulatorpath}/bispectra_bcm_emu_folded'
        },
        'prior': { # Training ranges of emulators
                'k':[0.0001,20],
                'M1_z0_cen': [9.000497821926116, 12.997892823056496], 
                'M_c': [10.009180624129629, 15.99716430647626], 
                'beta': [-0.9967784660541272, 0.6992383181501483], 
                'eta': [-0.6977833279473113, 0.1991947243758576], 
                'expfactor':[0.24105850724670164,1.0104795126675927],
                'theta_inn': [-1.9998000600318366, -0.00020501523840121827],
                'Omega_m': [0.23008603805291986, 0.39969071100893877],
                'Omega_b': [0.04000982924130305, 0.059994733919925755],
                'sigma8': [0.7300666536240268, 0.8999825383034264],
                'theta_out': [0, 0.42],
                'M_inn': [9, 13.5],
            },
        'powerspec_baryonification_type': 'user' # Baryionification model for powerspectrum. Options are 'baccoemu_boost', 'user', 'None'
}

parameter_list = load_lhs_from_file("lhs_samples.json")
import multiprocessing as mp

if __name__ == "__main__":
    mp.set_start_method("spawn")  # Ensure proper CUDA initialization

    results = parallel_getMap3(parameter_list=parameter_list, nzs=nzs, baryon_dict=baryon_dict)

    np.save("results.npy", results)