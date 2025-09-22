import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy import integrate
from copy import deepcopy
from tqdm import tqdm
import threepoint_py
import multiprocessing as mp
import euclidlib as el
import time
from scipy.interpolate import CubicSpline


nbt = 40 
theta_min = 0.1
theta_max = 300
theta_edges = np.geomspace(theta_min, theta_max, nbt + 1)/60
theta_centers = (theta_edges[:-1] + theta_edges[1:]) / 2.0

theta_rad = np.deg2rad(theta_centers)  # in radians



zm = 0.9
z0 = zm/np.sqrt(2)
step = 0.0001
z = np.arange(0,3,step) + step/2

nz = (z/z0)**2*np.exp(-(z/z0)**(3/2))
nz = nz/np.sum(nz)
nzs = np.array([[z,nz]])

Omega_nu = 0.0013905148782398834

# print('Hello, we have %s parameter sets to compute xipm'%(para_values.shape[0]))

def compute_xipm_gro(h, S8, OmB, OmC, ns, As, AIA):
    start_time = time.time()
  
    # Setting up cosmology and doing precomputations of non-linear regime

    baryon_dict = None
    non_linear_powerspectrum_fname = None             
    baryon_parameters = { # Parameters for the baryonification
                    'logT_AGN': 8.0
    }

    Omega_m = OmC + OmB + Omega_nu
    sigma8 = S8/np.sqrt(Omega_m/0.3)

    

    cosmo_camb_feedback=threepoint_py.cosmology_numba(h=h, sigma8=sigma8, OmB=OmB, OmC=OmC, nS=ns, w=-1, OmL=1-Omega_m, As=As,
                                        zmax=3, # Maximal redshift
                                        kmax=300,
                                        kmin=1e-6,
                                        baryon_dict=baryon_dict, # Baryonification settings
                                        baryon_parameters=baryon_parameters, # Baryonification parameters
                                        powerspec='camb_mead2020', powerspec_type='non_linear',
                                        camb_powerspectrum_interpolation=True,
                                        camb_number_points_interpolation=2000,
                                        non_linear_powerspectrum_fname=non_linear_powerspectrum_fname,# Power spec settings
                                        baryonify=False, # Whether to do baryonification or not
                                        )

    # Setting up limber calculation
    limber=threepoint_py.limber(cosmo_camb_feedback, nzs, A_IA=AIA)
    
    # Setting up COSEBIs


    xipmCalculator=threepoint_py.xipm(limber=limber, nell=2**10,ell_max=100_000)

    
    xiplus = [] 
    ximinus = []
    
    for theta in theta_rad:
        xiplus.append(xipmCalculator.xiplus(theta=theta,nell=2**15, tomo1=0,tomo2=0))
        ximinus.append(xipmCalculator.ximinus(theta=theta,nell=2**15, tomo1=0,tomo2=0))
        
    xiplus = np.array(xiplus).flatten()
    ximinus = np.array(ximinus).flatten()
    
    return np.concatenate((xiplus, ximinus))



H0 =  68.1
h = H0/100.
sigma8 = 0.807
Omega_nu = 0.0013905148782398834
Omega_b = 0.0486 
Omega_m = 0.306
Omega_cdm = (Omega_m - Omega_b -Omega_nu)

ns = 0.967

As=2.099e-9
S8 = sigma8 * np.sqrt(Omega_m/0.3)
AIA = 0.0
logT_AGN = 8.0

data_Flamingo_Gr0 = compute_xipm_gro(h = h, S8 = S8, OmB = Omega_b, OmC = Omega_cdm, ns = ns, As = As, AIA = AIA)


print(data_Flamingo_Gr0)