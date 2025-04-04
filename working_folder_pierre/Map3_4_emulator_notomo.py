# The following lines are needed if you have a tensorflow version >= 2.16.0, due to the keras version
import os
from pathlib import Path

os.environ['TF_USE_LEGACY_KERAS'] = "1"

# Import of threepoint package
import threepoint_py

# External imports
import numpy as np
import matplotlib.pyplot as plt

import warnings
warnings.filterwarnings("ignore")

from tqdm import tqdm

import multiprocessing as mp

emulatorpath=os.path.abspath('emulators/') # Path to trained emulators

baryon_dict = { # Dictionary with baryonification settings
        'files': {     # Files for emulators
                'powerspectrum_emulator_file':f'{emulatorpath}/powerspectra_ratio_bcm_emu_folded',
                'bispectrum_emulator_file':f'{emulatorpath}/bispectra_ratio_bcm_emu_folded',
                'reduced_bispectrum_emulator_file': None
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

non_linear_powerspectrum_fname = '/Users/pierreburger/GitHub/threepoint_py/emulators/NN_emulator_PCA6_0.95_300_400n_paired_comb/'      
                 


from scipy.interpolate import CubicSpline
zm = 0.9
z0 = zm/np.sqrt(2)
step = 0.0001
z = np.arange(0,3,step) + step/2

nz = (z/z0)**2*np.exp(-(z/z0)**(3/2))
nz = nz/np.sum(nz)
nzs = np.array([[z,nz]])

recompute=False

def compute_Map3(para):
    
    print(para)
    
    fname = Path(f'/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/Map3/Map3_{int(para[8])}_nell64_nphi512.npy')
    if((recompute)or(fname.exists()==False)):
    
        baryon_parameters = { # Parameters for the baryonification
                    'M1_z0_cen': para[3], 
                    'M_c': para[4], 
                    'beta': para[5], 
                    'eta': para[6], 
                    'theta_inn': para[7],
                    'theta_out': 0.0,
                    'M_inn': np.log10(2.3e13)
        }


        # Setting up cosmology and doing precomputations of non-linear regime

        cosmo=threepoint_py.cosmology_numba(h=0.681, sigma8=para[2], OmB=para[1], OmC=para[0]-para[1], nS=0.967, w=-1.0, OmL=1-para[0], # Cosmological parameters
                                            zmax=3, # Maximal redshift
                                            baryon_dict=baryon_dict, # Baryonification settings
                                            baryon_parameters=baryon_parameters, # Baryonification parameters
                                            powerspec='halofit', powerspec_type='non_linear', # Power spec settings
                                            non_linear_powerspectrum_fname=non_linear_powerspectrum_fname
                                            )

            
        
        cosmo.baryonify=True
        cosmo.powerspec_baryonification_type = 'user' # Set Bacco boost
        lim_noBaryons=threepoint_py.limber(cosmo, nzs, bispec_type='direct')
        

        # Setting up aperture statistics
        apStat_noBaryons=threepoint_py.apertureStatistics(lim_noBaryons, precomputeBispectra=True, precomputePowerspectra=False, z_points=100, nell=64, ell_max=10000, nphi=512)                   
        thetas=[2,4,8,16,32]
        Map3=[]
        for i in np.arange(0,len(thetas)):
            for j in np.arange(i,len(thetas)):
                for k in tqdm(np.arange(j,len(thetas)),desc=f'theta {thetas[i]}-{thetas[j]}'):
                    theta1,theta2,theta3=np.deg2rad(thetas[i]/60),np.deg2rad(thetas[j]/60),np.deg2rad(thetas[k]/60)
                    Map3.append(apStat_noBaryons.Map3(theta1, theta2, theta3, tomo1=0, tomo2=0, tomo3=0))

        Map3 = np.array(Map3)
        
        np.save(f'/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/Map3/Map3_{int(para[8])}_nell64_nphi512',Map3)
    else:

        print('loading',para)
        Map3 = np.load(f'/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/Map3/Map3_{int(para[8])}_nell64_nphi512.npy')

    return Map3

    
    
if __name__ == "__main__":
    # Required for Windows/macOS to prevent the RuntimeError
    mp.freeze_support()

    # List of inputs
    
    params = np.load('/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/params_4_emualtion_notomo.npz')
    params = params['samples']
    params = np.append(params.T,[np.arange(0,params.shape[0])],axis=0).T

    # Create a pool with the number of available CPU cores
    with mp.Pool(processes=16) as pool:
        results = pool.map(compute_Map3, params)
        
    
    np.save('/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/Map3_models_nell64_nphi512',results)
    
