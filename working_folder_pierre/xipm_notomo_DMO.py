# The following lines are needed if you have a tensorflow version >= 2.16.0, due to the keras version
import os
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
                'reduced_bispectrum_emulator_file':f'{emulatorpath}/bispectra_ratio_bcm_emu_folded',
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




    
baryon_parameters = { # Parameters for the baryonification
            'M1_z0_cen': 11.0, 
            'M_c': 12.0, 
            'beta': 0.0, 
            'eta': 0.0, 
            'theta_inn': -1.0,
            'theta_out': 0.0,
            'M_inn': np.log10(2.3e13)
}


# Setting up cosmology and doing precomputations of non-linear regime

# cosmo=threepoint_py.cosmology_numba(h=0.681, sigma8=0.807, OmB=0.0486, OmC=0.306-0.0486, nS=0.967, w=-1.0, OmL=1-0.306, # Cosmological parameters
#                                     zmax=3, # Maximal redshift
#                                     baryon_dict=baryon_dict, # Baryonification settings
#                                     baryon_parameters=baryon_parameters, # Baryonification parameters
#                                     powerspec='halofit', powerspec_type='non_linear', # Power spec settings
#                                     non_linear_powerspectrum_fname = non_linear_powerspectrum_fname
#                                     )

# cosmo=threepoint_py.cosmology_numba(h=0.682, sigma8=0.760, OmB=0.0473, OmC=0.305-0.0473, nS=0.965, w=-1.0, OmL=1-0.305, # Cosmological parameters
#                                     zmax=3, # Maximal redshift
#                                     baryon_dict=baryon_dict, # Baryonification settings
#                                     baryon_parameters=baryon_parameters, # Baryonification parameters
#                                     powerspec='halofit', powerspec_type='non_linear', # Power spec settings
#                                     non_linear_powerspectrum_fname = non_linear_powerspectrum_fname
#                                     )

cosmo=threepoint_py.cosmology_numba(h=0.673, sigma8=0.812, OmB=0.0494, OmC=0.316-0.0494, nS=0.966, w=-1.0, OmL=1-0.316, # Cosmological parameters
                                    zmax=3, # Maximal redshift
                                    baryon_dict=baryon_dict, # Baryonification settings
                                    baryon_parameters=baryon_parameters, # Baryonification parameters
                                    powerspec='halofit', powerspec_type='non_linear', # Power spec settings
                                    non_linear_powerspectrum_fname = non_linear_powerspectrum_fname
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

print(xiplus)
# np.save(f'/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/xipm/xipm_DMO_Flamingo_lowsigma8',[xiplus,ximinus])


    
