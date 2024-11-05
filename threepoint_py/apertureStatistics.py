import numpy as np
from scipy.interpolate import RegularGridInterpolator, interp1d

from scipy import integrate
from numba import njit
from .constants import *

@njit
def custom_interpolate(ell1_values, ell2_values, phi_values, bkappa_grid, ell1, ell2, phi):
    i = np.searchsorted(ell1_values, ell1) - 1
    j = np.searchsorted(ell2_values, ell2) - 1
    k = np.searchsorted(phi_values, phi) - 1
    
    # Handle boundaries
    i = max(min(i, len(ell1_values) - 2), 0)
    j = max(min(j, len(ell2_values) - 2), 0)
    k = max(min(k, len(phi_values) - 2), 0)
    
    x1, x2 = ell1_values[i], ell1_values[i+1]
    y1, y2 = ell2_values[j], ell2_values[j+1]
    z1, z2 = phi_values[k], phi_values[k+1]
    
    # Trilinear interpolation
    f111 = bkappa_grid[i, j, k]
    f112 = bkappa_grid[i, j, k+1]
    f121 = bkappa_grid[i, j+1, k]
    f122 = bkappa_grid[i, j+1, k+1]
    f211 = bkappa_grid[i+1, j, k]
    f212 = bkappa_grid[i+1, j, k+1]
    f221 = bkappa_grid[i+1, j+1, k]
    f222 = bkappa_grid[i+1, j+1, k+1]
    
    f11 = (f111 * (z2 - phi) + f112 * (phi - z1)) / (z2 - z1)
    f12 = (f121 * (z2 - phi) + f122 * (phi - z1)) / (z2 - z1)
    f21 = (f211 * (z2 - phi) + f212 * (phi - z1)) / (z2 - z1)
    f22 = (f221 * (z2 - phi) + f222 * (phi - z1)) / (z2 - z1)
    
    f1 = (f11 * (y2 - ell2) + f12 * (ell2 - y1)) / (y2 - y1)
    f2 = (f21 * (y2 - ell2) + f22 * (ell2 - y1)) / (y2 - y1)
    
    return (f1 * (x2 - ell1) + f2 * (ell1 - x1)) / (x2 - x1)


@njit
def custom_interpolate_1d(x_values, y_values, x):
    # Find the interval in x_values that contains x
    i = np.searchsorted(x_values, x) - 1

    # Handle boundaries: make sure i is within the valid range
    i = max(min(i, len(x_values) - 2), 0)
    
    # Get the x-values and y-values at the interval boundaries
    x1, x2 = x_values[i], x_values[i+1]
    y1, y2 = y_values[i], y_values[i+1]

    # Linear interpolation formula
    return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

@njit
def uHat(eta):
    tmp = 0.5 * eta**2
    return tmp * np.exp(-tmp)


@njit
def integrand_Map3_helper(ell1, ell2, phi, theta1, theta2, theta3, bkappas, ell1_values, ell2_values, phi_values):
    ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))

    # Interpolate bkappa
    
    bk=custom_interpolate(ell1_values, ell2_values, phi_values, bkappas, ell1, ell2, phi)

    return ell1 * ell2 * bk * uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)


@njit
def integrand_Map2_helper(ell, theta, pkappas, ell_values):

    # Interpolate bkappa
    pk = custom_interpolate_1d(ell_values, pkappas, ell)    

    return ell **2 * pk * uHat(ell * theta) **2



class apertureStatistics:
    def __init__(self, limber, precomputeBispectra=True, precomputePowerspectra=True) -> None:
        self.limber = limber
        self.Ntomos = self.limber.Ntomo

        if limber.AIA==None:
            print("No AIA specified, computing for only cosmic shear")
            self.calculateIA=False
        else:
            print(f"Using A_IA={limber.AIA} and eta={limber.eta}")
            self.calculateIA=True
        
        if precomputeBispectra:
            print("Starting precomputation of bispectra")
            
            self.precompute_bkappa_allTomos()

            print("Finished precomputation of bispectra")

        if precomputePowerspectra:
            print("Starting precomputation of Powerspectrum")

            self.precompute_pkappa_allTomos()
            print("Finished precomputing powerspectrum")

    def precompute_bkappa_allTomos(self, ell1_range=[1, 20000], ell2_range=[1, 20000], phi_range=[0, 2*np.pi]):
        self.bkappas={}

        self.ell1_values = np.logspace(np.log10(ell1_range[0]), np.log10(ell1_range[1]), 20)  # Logarithmically spaced
        self.ell2_values = np.logspace(np.log10(ell2_range[0]), np.log10(ell2_range[1]), 20)  # Logarithmically spaced
        self.phi_values = np.linspace(*phi_range, 20)  # Linearly spaced


        for tomo1 in range(self.Ntomos):
            for tomo2 in range(tomo1, self.Ntomos):
                for tomo3 in range(tomo2, self.Ntomos):
                    combi=f"{tomo1}-{tomo2}-{tomo3}"

                    self.bkappas[combi]=self.precompute_bkappa(self.ell1_values, self.ell2_values, self.phi_values, tomo1, tomo2, tomo3)


    def precompute_bkappa(self, ell1_values, ell2_values, phi_values, tomo1, tomo2, tomo3):

        # Compute bkappa values on the grid
        bkappa_grid = np.zeros((len(ell1_values), len(ell2_values), len(phi_values)))
        for i, ell1 in enumerate(ell1_values):
            for j, ell2 in enumerate(ell2_values):
                for k, phi in enumerate(phi_values):
                    ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))
                    bkappa_grid[i, j, k] = self.limber.bispectrum_projected(ell1, ell2, ell3, tomo1, tomo2, tomo3)


        # Create an interpolator
        return bkappa_grid
    



    def integrand_Map3(self, ell1, ell2, phi, theta1, theta2, theta3, tomo1, tomo2, tomo3):
        combi=f"{tomo1}-{tomo2}-{tomo3}"

        return integrand_Map3_helper(ell1, ell2, phi, theta1, theta2, theta3, self.bkappas[combi], 
                                     self.ell1_values, self.ell2_values, self.phi_values)


    def Map3(self, theta1, theta2, theta3, tomo1=0, tomo2=0, tomo3=0):
        # Define the integration limits
        lMax = 10. / np.min([theta1, theta2, theta3])
        ell1_limits = [1, lMax]
        ell2_limits = [1, lMax]
        phi_limits = [0, 2 * np.pi]

        # Wrapper function to pass the additional parameters
        def integrand_wrapper(ell1, ell2, phi):
            return self.integrand_Map3(ell1, ell2, phi, theta1, theta2, theta3, tomo1, tomo2, tomo3)
        
        # Integration options
        opts = {'epsrel': epsrel, 'limit': 15}

        # Perform the integration
        result, error = integrate.nquad(integrand_wrapper, [ell1_limits, ell2_limits, phi_limits], opts=opts)

        # Prefactor
        prefactor = 1. / 8 / np.pi**3

        return result * prefactor
    
    def precompute_pkappa_allTomos(self, ell_range=[1, 20000]):
        self.pkappas={}

        self.ell_values = np.logspace(np.log10(ell_range[0]), np.log10(ell_range[1]), 20)  # Logarithmically spaced
        
        for tomo1 in range(self.Ntomos):
            for tomo2 in range(tomo1, self.Ntomos):
                combi=f"{tomo1}-{tomo2}"

                self.pkappas[combi]=self.precompute_pkappa(self.ell_values, tomo1, tomo2)

    

    def precompute_pkappa(self, ell_values, tomo1, tomo2):

        # Compute bkappa values on the grid
        pkappa_grid = self.limber.powerspectrum_projected(ell_values, tomo1, tomo2)

        return pkappa_grid


    def integrand_Map2(self, ell, theta, tomo1, tomo2):
        combi=f"{tomo1}-{tomo2}"

        return integrand_Map2_helper(ell, theta, self.pkappas[combi], self.ell_values)


    def Map2(self, theta, tomo1=0, tomo2=0):
        # Define the integration limits
        lMax = 10. / theta
        ell_limits = [1, lMax]
        
        # Wrapper function to pass the additional parameters
        def integrand_wrapper(ell):
            return self.integrand_Map2(ell, theta, tomo1, tomo2)
        
        # Integration options
        opts = {'epsrel': epsrel, 'limit': 15}

        # Perform the integration
        result, error = integrate.nquad(integrand_wrapper, [ell_limits], opts=opts)

        # Prefactor
        prefactor = 1. / 4 / np.pi**2

        return result * prefactor