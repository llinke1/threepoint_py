########### AT SOME POINT THIS SHOULD BE INCLUDED INTO THE APERTURE STATISTICS FILE #################

import numpy as np
import scipy.special as sp
import mpmath as mp
from scipy import integrate
from .constants import *
from tqdm import tqdm  # For progress bars

from .utility import *


def S(n: int, b: float) -> float:
    """
    Computes the integral \( \int_0^b dx \ x^{n-1} J_n(x) \) from Appendix of 
    https://ui.adsabs.harvard.edu/abs/2012A%26A...542A.122A/abstract.
    This is a helper function for the analytical Hankel transform of the U-filter.

    Args:
        n (int): Order of the Bessel function.
        b (float): Upper limit of the integral.

    Raises:
        ValueError: If `n` is not an integer.
        ValueError: If `n` is smaller than -1, for which the integral does not converge.

    Returns:
        float: Computed value of the integral.
    """
    if not isinstance(n, int):
        raise ValueError("n must be an integer.")
    if n < -1:
        raise ValueError("n cannot be smaller than -1.")
    
    b = np.asarray(b)  # Ensure b is a numpy array
    
    J0 =  sp.j0(b)
    J1 = sp.j1(b)
    
    if n == 0:
        return b * J1
    elif n == -1:
        return b * np.vectorize(lambda x: float(mp.hyp1f2(0.5, 1, 1.5, -x**2 / 4)))(b)
    else:
        return b**(n+1) * J1 + n * b**n * J0 - n**2 * S(n-2, b)
 

def uHat_starlet_analytical(eta: np.ndarray) -> float:
    """
    Computes the analytical Hankel transform of the starlet U-filter.

    Warning:
        This implementation is not numerically stable for small `eta` (<=1e-2). 
        To avoid instability, values below 2e-2 are replaced with  value for `eta=2e-2`.

    Args:
        eta (np.ndarray or float): Dimensionless argument \( \hat{u} \), corresponds to \( \theta \ell \).

    Returns:
        float: Computed value of \( \hat{u} \).
    """
    eta = np.asarray(eta)  # Ensure eta is a numpy array
    eta_safe = np.clip(eta, 2e-2, 100)  # Avoid instability for small eta

    factor1 = S(0, 0.5 * eta_safe) * 0.125 * eta_safe**3 - S(1, 0.5 * eta_safe) * 0.75 * eta_safe**2
    factor1 += S(2, 0.5 * eta_safe) * 1.5 * eta_safe - S(3, 0.5 * eta_safe)
    
    factor2 = S(0, eta_safe) * eta_safe**3 - S(1, eta_safe) * 3 * eta_safe**2
    factor2 += S(2, eta_safe) * 3 * eta_safe - S(3, eta_safe)
    
    factor3 = S(0, 2 * eta_safe) * 8 * eta_safe**3 - S(1, 2 * eta_safe) * 12 * eta_safe**2
    factor3 += S(2, 2 * eta_safe) * 6 * eta_safe - S(3, 2 * eta_safe) 
    

    result = (2 * np.pi) * (-128 / 9 * factor1 + 4 * factor2 - 1 / 9 * factor3)/eta_safe**5
    
    return result

def U_starlet(y: float) -> float:
    """
    Computes the U-filter for the starlet transform in real space.
    
    Implements Eq. (14) from https://ui.adsabs.harvard.edu/abs/2012MNRAS.423.3405L/abstract.

    Args:
        y (float): Dimensionless parameter \( \theta / \theta_{ap} \).

    Warning:
        The input must be dimensionless (\( \theta / \theta_{ap} \)). 
        The output is also dimensionless and needs to be multiplied by \( 1 / \theta_{ap}^2 \) 
        to obtain a filter with dimensions.
        
    Returns:
        float: Computed value of the U-filter.
    """
    result = 93*y**3
    result -=64*(np.abs(0.5-y)**3+(0.5+y)**3)
    result +=18*(np.abs(1-y)**3+np.abs(1+y)**3)
    result -=0.5*(np.abs(2-y)**3+np.abs(2+y)**3)
    return result/9


def uHat_starlet_numerical(eta: float) -> float:
    """
    Computes the numerical Hankel transform of the starlet U-filter.
    
    Args:
        eta (float): Dimensionless argument \( \hat{u} \), corresponds to \( \theta \ell \).
    
    Returns:
        float: Computed value of \( \hat{u} \).
    """
    def integrand(y, eta):
        return y*U_starlet(y)*sp.j0(eta*y)
    
    upper_bound=20 # Selected for <1% accuracy compared to upper_bound=300

    result = np.array([2 * np.pi * integrate.quad(integrand, 0, upper_bound, args=(l,))[0] for l in np.atleast_1d(eta)])
    return result if result.shape else result.item()

@njit
def uHat_starlet_interpolated(eta: float, etas: np.ndarray, us: np.ndarray): 
    """
    Computes the interpolated Hankel transform of the starlet U-filter using precomputed values.
    
    Note:
        This function is JIT-compiled using Numba for performance optimization.
    
    Args:
        eta (float): Input value.
        etas (np.ndarray): Precomputed eta values.
        us (np.ndarray): Precomputed U-filter values.
    
    Returns:
        float: Interpolated U-filter value.
    """
    return custom_interpolate_1d(etas, us, eta)

@njit
def integrand_Map3_helper_interpolatedU(ell1: float, ell2: float, phi: float, 
                                        theta1: float, theta2: float, theta3: float, 
                                        bkappas: np.ndarray, ell1_values: np.ndarray, ell2_values: np.ndarray, 
                                        phi_values: np.ndarray, us:np.ndarray, eta_values: np.ndarray):
    
    """
    Computes the integrand for the third-order aperture mass (Map3) statistic using interpolated U-filters.

    Note:
        This function is JIT compiled using Numba

    Args:
        ell1 (float): First angular frequency.
        ell2 (float): Second angular frequency.
        phi (float): Angle between `ell1` and `ell2` in radians.
        theta1 (float): First aperture radius. [rad]
        theta2 (float): Second aperture radius. [rad]
        theta3 (float): Third aperture radius. [rad]
        bkappas (np.ndarray): Precomputed bispectrum values.
        ell1_values (np.ndarray): Array of `ell1` values for interpolation.
        ell2_values (np.ndarray): Array of `ell2` values for interpolation.
        phi_values (np.ndarray): Array of `phi` values for interpolation.
        us (np.ndarray): Precomputed u-hat-filter values.
        eta_values (np.ndarray): Corresponding eta values for interpolation.

    Returns:
        float: Computed value of the integrand.
    """
    ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))

    # Interpolate bkappa
    bk=custom_interpolate(ell1_values, ell2_values, phi_values, bkappas, ell1, ell2, phi)

    u1 = uHat_starlet_interpolated(ell1*theta1, eta_values, us)
    u2 = uHat_starlet_interpolated(ell2*theta2, eta_values, us)
    u3 = uHat_starlet_interpolated(ell3*theta3, eta_values, us)

    return ell1 * ell2 * bk * u1 * u2 * u3

def integrand_Map3_helper_onTheFlyU(ell1, ell2, phi, theta1, theta2, theta3, bkappas, ell1_values, ell2_values, phi_values, utype):
    """
    Computes the integrand for the third-order aperture mass (Map3) statistic using U-filters computed on the fly.

    Args:
        ell1 (float): First angular frequency.
        ell2 (float): Second angular frequency.
        phi (float): Angle between `ell1` and `ell2` in radians.
        theta1 (float): First aperture radius.  [rad]
        theta2 (float): Second aperture radius. [rad]
        theta3 (float): Third aperture radius. [rad]
        bkappas (np.ndarray): Precomputed bispectrum values.
        ell1_values (np.ndarray): Array of `ell1` values for interpolation.
        ell2_values (np.ndarray): Array of `ell2` values for interpolation.
        phi_values (np.ndarray): Array of `phi` values for interpolation.
        utype (str): Type of U-filter computation, either 'analytical' or 'numerical'.

    Raises:
        ValueError: If `utype` is not 'analytical' or 'numerical'.

    Returns:
        float: Computed value of the integrand.
    """
    ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))

    # Interpolate bkappa
    bk=custom_interpolate(ell1_values, ell2_values, phi_values, bkappas, ell1, ell2, phi)

    if utype=="analytical":
        result= uHat_starlet_analytical(ell1 * theta1) * uHat_starlet_analytical(ell2 * theta2) * uHat_starlet_analytical(ell3 * theta3)
    elif utype=="numerical":
        result= uHat_starlet_numerical(ell1 * theta1) * uHat_starlet_numerical(ell2 * theta2) * uHat_starlet_numerical(ell3 * theta3)
    else:
        raise ValueError("utype needs to be 'analytical' or 'numerical'")

    return ell1 * ell2 * bk * result

@njit
def integrand_Map2_helper_interpolatedU(ell, theta, pkappas, ell_values, us, eta_values, shapenoise):
    """
    Computes the integrand for the second-order aperture mass (Map2) statistic using interpolated U-filters.

    Args:
        ell (float): Angular frequency.
        theta (float): Aperture radius. [rad]
        pkappas (np.ndarray): Precomputed power spectrum values.
        ell_values (np.ndarray): Array of `ell` values for interpolation.
        us (np.ndarray): Precomputed U-filter values.
        eta_values (np.ndarray): Corresponding eta values for interpolation.

    Returns:
        float: Computed value of the integrand.
    """
    # Interpolate powerspectrum
    pk = custom_interpolate_1d(ell_values, pkappas, ell)    

    u = uHat_starlet_interpolated(ell*theta, eta_values, us)


    return ell * (pk+shapenoise) * u * u

def integrand_Map2_helper_onTheFlyU(ell, theta, pkappas, ell_values, utype, shapenoise):
    """
    Computes the integrand for the second-order aperture mass (Map2) statistic using U-filters computed on the fly.

    Args:
        ell (float): Angular frequency.
        theta (float): Aperture radius.
        pkappas (np.ndarray): Precomputed power spectrum values.
        ell_values (np.ndarray): Array of `ell` values for interpolation.
        utype (str): Type of U-filter computation, either 'analytical' or 'numerical'.

    Raises:
        ValueError: If `utype` is not 'analytical' or 'numerical'.

    Returns:
        float: Computed value of the integrand.
    """
    # Interpolate powerspectrum
    pk = custom_interpolate_1d(ell_values, pkappas, ell)    

    if utype=="analytical":
            result= uHat_starlet_analytical(ell * theta)**2
    elif utype=="numerical":
            result= uHat_starlet_numerical(ell * theta)**2
    else:
        raise ValueError("utype needs to be 'analytical' or 'numerical'")
    
    return ell * (pk+shapenoise) * result




class apertureStatistics_starlet:
    """
    Class representing the aperture statistics computations using starlet transform.

    This class handles the precomputation and evaluation of bispectra, power spectra,
    and filter functions required for aperture mass statistics.
    """


    def __init__(self, limber, precomputeBispectra=True, precomputePowerspectra=True, precomputeUs=True, z_points=200, nell = 20, nphi = 20) -> None:
        """
        Initializes the apertureStatistics_starlet class.

        Args:
            limber: Object containing Limber approximation calculations.
            precomputeBispectra (bool, optional): Whether to precompute bispectra. Defaults to True.
            precomputePowerspectra (bool, optional): Whether to precompute power spectra. Defaults to True.
            precomputeUs (bool, optional): Whether to precompute filter function U-hat. Defaults to True.
            z_points (int, optional): Number of redshift points for integration. Defaults to 200.
            nell (int, optional): Number of ell grid points for bispectrum calculations. Defaults to 20.
            nphi (int, optional): Number of phi grid points for bispectrum calculations. Defaults to 20.
        """

        self.limber = limber
        self.Ntomos = self.limber.Ntomo
        self.z_points = z_points

        print("Using intrinsic alignments:", limber.IA_model)
        if limber.IA_model == "None":
            print("No IA model specified, computing for only cosmic shear")
        elif limber.IA_model == "NLA":
            print("Using NLA IA model with A_IA = ", limber.AIA)
        elif limber.IA_model == "NLA-z":
            print("Using NLA-z IA model with A_IA = ", limber.AIA, "and B_IA = ", limber.BIA)
        elif limber.IA_model == "NLA-M":
            print("Using NLA-M IA model with A_IA = ", limber.AIA, "and beta = ", limber.beta)
        else:
            raise ValueError("Invalid IA model specified. Choose from 'None', 'NLA', 'NLA-z', or 'NLA-M'.")
        
        
        if precomputeBispectra:
            print("Starting precomputation of bispectra")
            
            self.precompute_bkappa_allTomos(nell = nell, nphi = nphi )
            

            print("Finished precomputation of bispectra")

        if precomputePowerspectra:
            print("Starting precomputation of Powerspectrum")

            self.precompute_pkappa_allTomos()
            print("Finished precomputing powerspectrum")

        if precomputeUs:
            print("Starting precomputation of filter function uhat")
            self.precompute_us()
            print("Finished precomputing uhat")

    def precompute_us(self, eta_range=[1e-3, 100], neta = 1000):
        """
        Precomputes the filter function U-hat over a range of eta values.

        Args:
            eta_range (list, optional): Logarithmically spaced range of eta values. Defaults to [1e-3, 100].
            neta (int, optional): Number of eta grid points. Defaults to 1000.
        """
        self.etas = np.geomspace(eta_range[0], eta_range[1], neta)

        self.us = uHat_starlet_numerical(self.etas)


    def precompute_bkappa_allTomos(self, ell1_range=[1, 20000], ell2_range=[1, 20000], nell = 20, phi_range=[0, 2*np.pi], nphi = 20):
        """
        Precomputes the bispectrum (bkappa) on a 3D grid for all unique tomography combinations.

        Args:
            ell1_range : list, optional, default=[1, 20000]
                Range of `ell1` values for bispectrum grid.
            ell2_range : list, optional, default=[1, 20000]
                Range of `ell2` values for bispectrum grid.
            phi_range : list, optional, default=[0, 2*np.pi]
                Range of `phi` values for bispectrum grid. In radians.

        Notes
            Saves the computed `bkappa` grids in the `bkappas` dictionary, keyed by tomography combination.
        """

        self.bkappas={}

        self.ell1_values = np.logspace(np.log10(ell1_range[0]), np.log10(ell1_range[1]), nell)  # Logarithmically spaced
        self.ell2_values = np.logspace(np.log10(ell2_range[0]), np.log10(ell2_range[1]), nell)  # Logarithmically spaced
        self.phi_values = np.linspace(phi_range[0], phi_range[1], nphi)  # Linearly spaced


        for tomo1 in range(self.Ntomos):
            for tomo2 in range(tomo1, self.Ntomos):
                for tomo3 in tqdm(range(tomo2, self.Ntomos), desc=f"preparing tomo {tomo1}-{tomo2}"):
                    combi=f"{tomo1}-{tomo2}-{tomo3}"
                    
                    # self.bkappas[combi]=self.precompute_bkappa(self.ell1_values, self.ell2_values, self.phi_values, tomo1, tomo2, tomo3)
                    
                    ## making use of the symetrie that B is symetric in from 0 pi and and then from pi two 2pi.
                    if(nphi%2==0):
                        self.bkappas[combi] = self.precompute_bkappa(self.ell1_values, self.ell2_values, self.phi_values[:nphi//2], tomo1, tomo2, tomo3)
                        self.bkappas[combi] = np.concatenate((self.bkappas[combi],np.flip(self.bkappas[combi],axis=2)),axis=2)
                    else:
                        self.bkappas[combi] = self.precompute_bkappa(self.ell1_values, self.ell2_values, self.phi_values[:nphi//2+1], tomo1, tomo2, tomo3)
                        self.bkappas[combi] = np.concatenate((self.bkappas[combi],np.flip(self.bkappas[combi],axis=2)[:,:,1:]),axis=2)


    def precompute_bkappa(self, ell1_values, ell2_values, phi_values, tomo1, tomo2, tomo3):
        """
        Computes the bispectrum grid for a specific tomography combination.

        Args:
            ell1_values : numpy.ndarray
                1D array of `ell1` values for the grid.
            ell2_values : numpy.ndarray
                1D array of `ell2` values for the grid.
            phi_values : numpy.ndarray
                1D array of `phi` values for the grid. In radians.
            tomo1, tomo2, tomo3 : int
                Tomography bin indices.

        Returns:
            numpy.ndarray    3D array of computed `bkappa` values for the specified tomography combination.
        """


        # Compute bkappa values on the grid
        ## making use of the symetrie that B(ell1,ell2,phi)=B(ell2,ell1,phi)
        bkappa_grid = np.zeros((len(ell1_values), len(ell2_values), len(phi_values)))
        for i, ell1 in enumerate(ell1_values):
            for j in np.arange(i,len(ell2_values)): # Take only ell2 >= ell1 values
                for k, phi in enumerate(phi_values):
                    ell2 = ell2_values[j]
                    ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))
                    # bkappa_grid[i, j, k] = self.limber.bispectrum_projected(ell1, ell2, ell3, tomo1, tomo2, tomo3)
                    # Using Simpson integration for speed up
                    bkappa_grid[i, j, k] = self.limber.bispectrum_projected_simps(ell1, ell2, ell3, tomo1, tomo2, tomo3, z_points=self.z_points)
                    bkappa_grid[j, i, k] = bkappa_grid[i, j, k]

        return bkappa_grid
    

    def integrand_Map3(self, ell1, ell2, phi, theta1, theta2, theta3, tomo1, tomo2, tomo3, utype):
        """
        Calculates the integrand for the third-order aperture mass (Map3) statistic.

        Args:
            ell1 (float): First angular frequency.
            ell2 (float): Second angular frequency.
            phi (float): Angle between `ell1` and `ell2` in radians.
            theta1 (float): First aperture radius.
            theta2 (float): Second aperture radius.
            theta3 (float): Third aperture radius.
            tomo1 (int): First tomography bin index.
            tomo2 (int): Second tomography bin index.
            tomo3 (int): Third tomography bin index.
            utype (str): Type of U-filter computation ('interpolated', 'analytical', or 'numerical').

        Returns:
            float: Computed value of the integrand.
        """

        combi=f"{tomo1}-{tomo2}-{tomo3}"

        if utype=="interpolated":
            return integrand_Map3_helper_interpolatedU(ell1, ell2, phi, theta1, theta2, theta3, self.bkappas[combi], 
                                     self.ell1_values, self.ell2_values, self.phi_values, self.us, self.etas)
        elif (utype=="analytical") or (utype=="numerical"):
            return integrand_Map3_helper_onTheFlyU(ell1, ell2, phi, theta1, theta2, theta3, self.bkappas[combi], 
                                     self.ell1_values, self.ell2_values, self.phi_values, utype)
        else:
            raise ValueError("utype needs to be 'interpolated', 'analytical' or 'numerical'")


    def Map3(self, theta1, theta2, theta3, tomo1=0, tomo2=0, tomo3=0, utype="interpolated"):
        """
        Computes the third-order aperture mass statistic (Map3) by integrating the bispectrum.

        Args:
            theta1 (float): First aperture radius in radians.
            theta2 (float): Second aperture radius in radians.
            theta3 (float): Third aperture radius in radians.
            tomo1 (int, optional): First tomography bin index. Defaults to 0.
            tomo2 (int, optional): Second tomography bin index. Defaults to 0.
            tomo3 (int, optional): Third tomography bin index. Defaults to 0.
            utype (str, optional): Type of U-filter computation ('interpolated', 'analytical', or 'numerical'). Defaults to 'interpolated'.

        Returns:
            float: Computed value of the Map3 statistic.
        """

        if (utype!="numerical") and (utype!="analytical") and (utype!="interpolated"):
            raise ValueError("utype needs to be 'analytical', 'numerical', or 'interpolated'")

        # Define the integration limits
        lMax = 10. / np.min([theta1, theta2, theta3])
        ell1_limits = [1, lMax]
        ell2_limits = [1, lMax]
        phi_limits = [0, 2 * np.pi]

        # Wrapper function to pass the additional parameters
        def integrand_wrapper(ell1, ell2, phi):
            return self.integrand_Map3(ell1, ell2, phi, theta1, theta2, theta3, tomo1, tomo2, tomo3, utype)
        
        # Integration options
        opts = {'epsrel': Map3_epsrel, 'limit': 15}

        # Perform the integration
        result, error = integrate.nquad(integrand_wrapper, [ell1_limits, ell2_limits, phi_limits], opts=opts)

        # Prefactor
        prefactor = 1. / 8 / np.pi**3

        return result * prefactor
    
    def precompute_pkappa_allTomos(self, ell_range=[1, 20000]):
        """
        Precomputes the power spectrum (pkappa) on a 1D grid for all unique tomography combinations.

        Parameters
        ----------
        ell_range : list, optional, default=[1, 20000]
            Range of `ell` values for power spectrum grid.

        Notes
        -----
        Saves computed `pkappa` values in `pkappas`, keyed by tomography combination.
        """

        self.pkappas={}

        self.ell_values = np.logspace(np.log10(ell_range[0]), np.log10(ell_range[1]), 20)  # Logarithmically spaced
        
        for tomo1 in range(self.Ntomos):
            for tomo2 in tqdm(range(tomo1, self.Ntomos), desc=f"preparing tomo {tomo1}"):
                combi=f"{tomo1}-{tomo2}"

                self.pkappas[combi]=self.precompute_pkappa(self.ell_values, tomo1, tomo2)

    

    def precompute_pkappa(self, ell_values, tomo1, tomo2):
        """
        Computes the power spectrum grid for a specific tomography combination.

        Parameters
        ----------
        ell_values : numpy.ndarray
            1D array of `ell` values for the grid.
        tomo1, tomo2 : int
            Tomography bin indices.

        Returns
        -------
        numpy.ndarray
            1D array of computed `pkappa` values for the specified tomography combination.
        """

        # Compute bkappa values on the grid
        pkappa_grid = self.limber.powerspectrum_projected(ell_values, tomo1, tomo2)

        return pkappa_grid


    def integrand_Map2(self, ell, theta, tomo1, tomo2, utype, shapenoise):
        """
        Calculates the integrand for the second-order aperture mass (Map2) statistic.

        Args:
            ell (float): Angular frequency.
            theta (float): Aperture radius in radians.
            tomo1 (int): First tomography bin index.
            tomo2 (int): Second tomography bin index.
            utype (str): Type of U-filter computation ('interpolated', 'analytical', or 'numerical').

        Returns:
            float: Computed value of the integrand.
        """
        combi=f"{tomo1}-{tomo2}"

        if utype=="interpolated":
            return integrand_Map2_helper_interpolatedU(ell, theta, self.pkappas[combi], self.ell_values, self.us, self.etas, shapenoise)
        elif (utype=="numerical") or (utype=="analytical"):
            return integrand_Map2_helper_onTheFlyU(ell, theta, self.pkappas[combi], self.ell_values, utype, shapenoise)
        else:
            raise ValueError("utype needs to be 'interpolated', 'analytical' or 'numerical'")

    def Map2(self, theta, tomo1, tomo2, utype="interpolated", shapenoise=0):
        """
        Calculates the second-order aperture mass (Map2) statistic.

        Args:
            theta (float): Aperture radius in radians.
            tomo1 (int): First tomography bin index.
            tomo2 (int): Second tomography bin index.
            utype (str, optional): Type of U-filter computation ('interpolated', 'analytical', or 'numerical'). Defaults to 'interpolated'.

        Returns:
            float: Computed value of the Map2 statistic.
        """
  
        if (utype!="numerical") and (utype!="analytical") and (utype!="interpolated"):
            raise ValueError("utype needs to be 'analytical' or 'numerical'")
        
        # Define the integration limits
        lMax = 10. / theta
        ell_limits = [1, lMax]
        
        # Wrapper function to pass the additional parameters
        def integrand_wrapper(ell):
            return self.integrand_Map2(ell, theta, tomo1, tomo2, utype, shapenoise)
        
        # Integration options
        opts = {'epsrel': Map2_epsrel, 'limit': 15}

        # Perform the integration
        result, error = integrate.nquad(integrand_wrapper, [ell_limits], opts=opts)

        # Prefactor
        prefactor = 1. / 2 / np.pi

        return result * prefactor