import numpy as np
from numba import njit
from scipy import integrate

from .apertureStatistics import uHat
from .constants import *



class apertureStatistics_z_dependent:

    def __init__(self, cosmo, ell_min = 1, ell_max = 2000) -> None:
        
        self.cosmo=cosmo

        self.ell_min=ell_min
        self.ell_max=ell_max

    def Map3(self, theta1, theta2, theta3, z):

        ell1_limits=[self.ell_min, self.ell_max]
        ell2_limits=[self.ell_min, self.ell_max]
        phi_limits=[0, np.pi]

        # Wrapper function to pass the additional parameters
        def integrand_wrapper(ell1, ell2, phi):
            return self.integrand_Map3(ell1, ell2, phi, 
                                    theta1, theta2, theta3, z)
        
        # Integration options
        opts = {'epsrel': Map3_epsrel, 'limit': 15}

        # Perform the integration
        result, error = integrate.nquad(integrand_wrapper, [ell1_limits, ell2_limits, phi_limits], opts=opts, full_output = False)
            
        # Prefactor
        prefactor = 1. / 8 / np.pi**3

        return 2 * result * prefactor

    def integrand_Map3(self, ell1, ell2, phi, theta1, theta2, theta3, z):
    
        ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))

        chi=self.cosmo.calc_fk(z)

        B=self.cosmo.bispec(ell1/chi, ell2/chi, ell3/chi, z)

        return ell1*ell2*B*uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)
    
    