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
                'powerspectrum_emulator_file':f'{emulatorpath}/powerspectra_ratio_emu_900_withk_64',
                'bispectrum_emulator_file':f'{emulatorpath}/bispectra_ratio_emu_900_withk_32'
        },
        'prior': { # Training ranges of emulators
                'k':[0.054232888,4.5135617],
                'M1_z0_cen': [9.00004692, 1.29976369e+01], 
                'M_c': [10.00264643, 1.59959142e+01], 
                'beta': [-0.99969252, 6.99793930e-01], 
                'eta': [-0.69881462, 6.99078333e-01], 
                'expfactor':[0.270535,9.99021000e-01],
                'f_b': [0.10034641, 4.99922698e-01], 
                'theta_inn': [-1.99816647, -2.14770316e-04],
                'theta_out': [0, 0.42],
                'M_inn': [9, 13.5],
            },
        'powerspec_baryonification_type': 'user' # Baryionification model for powerspectrum. Options are 'baccoemu_boost', 'user', 'None'
}

non_linear_powerspectrum_fname = '/Users/pierreburger/GitHub/threepoint_py/emulators/NN_emulator_PCA6_0.95_300_400n_paired_comb/'
          


from scipy.interpolate import CubicSpline
zm = 0.9
z0 = zm/np.sqrt(2)
step = 0.05
z = np.arange(0,2.63,step) + step/2

nz = (z/z0)**2*np.exp(-(z/z0)**(3/2))
nz = nz/np.sum(nz)
nzs = np.array([[z,nz]])

recompute = False

def compute_xipm(para):
    print(para)
    
    fname = Path(f'outputs/xipm/xipm_{int(para[8])}.npy')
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

        cosmo=threepoint_py.cosmology_numba(h=0.681, sigma8=para[2], OmB=para[1], OmC=para[0], nS=0.967, w=-1.0, OmL=1-para[0]-para[1], # Cosmological parameters
                                            zmax=2.63, # Maximal redshift
                                            baryon_dict=baryon_dict, # Baryonification settings
                                            baryon_parameters=baryon_parameters, # Baryonification parameters
                                            powerspec='baccoemu', powerspec_type='non_linear', # Power spec settings
                                            non_linear_powerspectrum_fname=non_linear_powerspectrum_fname# Power spec settings
                                            )

            
        
        cosmo.baryonify=True
        cosmo.powerspec_baryonification_type = 'user' # Set Bacco boost
        lim_noBaryons=threepoint_py.limber(cosmo, nzs)
        

        # Setting up aperture statistics
        xipmCalculator=threepoint_py.xipm(lim_noBaryons, nell=256)                    
        
        xi_kappa_lc0 = np.load('/Users/pierreburger/Graham/Flamingo/outputs/xi_kappa/xi_kappa_lc0.npz')
        thetas = np.mean(xi_kappa_lc0['theta_kappa_DMO'],axis=0)
                
        xiplus = []
        ximinus = []
        for theta in tqdm(thetas):
            xiplus.append(xipmCalculator.xiplus(theta=np.radians(theta/60),nell=2**13, tomo1=0,tomo2=0))
            ximinus.append(xipmCalculator.ximinus(theta=np.radians(theta/60),nell=2**13, tomo1=0,tomo2=0))
        xiplus = np.array(xiplus)
        ximinus = np.array(ximinus)
        
        np.savez(f'outputs/xipm/xipm_{int(para[8])}',xiplus=xiplus,ximinus=ximinus)
    else:
        
        xiplus = np.load(f'outputs/xipm/xipm_{int(para[8])}.npy')['xiplus']
        ximinus = np.load(f'outputs/xipm/xipm_{int(para[8])}.npy')['ximinus']
        
    return [xiplus,ximinus]

    
    
if __name__ == "__main__":
    # Required for Windows/macOS to prevent the RuntimeError
    mp.freeze_support()

    # List of inputs
    
    params = np.load('outputs/params_4_emualtion_notomo.npy')[0:1]
    params = np.append(params.T,[np.arange(0,params.shape[0])],axis=0).T

    # Create a pool with the number of available CPU cores
    with mp.Pool(processes=2) as pool:
        results = pool.map(compute_xipm, params)
        
    
    # np.save('outputs/xipm_models_nell256',results)
    

# params = np.load('outputs/params_4_emualtion_notomo.npy')
# params = np.append(params.T,[np.arange(0,params.shape[0])],axis=0).T

# results = []
# for para in params:
#     print(para)
#     results.append(compute_Map2(para=para))
# np.save('outputs/Map2',results)