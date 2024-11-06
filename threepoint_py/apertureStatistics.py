import numpy as np

from scipy import integrate
from numba import njit
from .constants import *

@njit
def custom_interpolate(ell1_values, ell2_values, phi_values, bkappa_grid, ell1, ell2, phi):
    """
    Performs trilinear interpolation on a 3D grid of `bkappa` values based on the given 
    `ell1`, `ell2`, and `phi` coordinates. 

    Parameters
    ----------
    ell1_values : numpy.ndarray
        1D array of `ell1` coordinate values in ascending order.
    ell2_values : numpy.ndarray
        1D array of `ell2` coordinate values in ascending order.
    phi_values : numpy.ndarray
        1D array of `phi` coordinate values in ascending order.
    bkappa_grid : numpy.ndarray
        3D array containing `bkappa` values, where each entry corresponds to a specific 
        combination of `ell1`, `ell2`, and `phi` values.
    ell1 : float
        Target `ell1` coordinate for interpolation.
    ell2 : float
        Target `ell2` coordinate for interpolation.
    phi : float
        Target `phi` coordinate for interpolation.

    Returns
    -------
    float
        Interpolated `bkappa` value at the specified (`ell1`, `ell2`, `phi`) point.

    Notes
    -----
    This function assumes that `ell1_values`, `ell2_values`, and `phi_values` are 
    uniformly spaced and ordered in ascending fashion. The method will perform 
    boundary checks and handle cases where the coordinates fall at the edges of 
    the grid.
    """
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
    """
    Performs linear interpolation on a 1D grid of `y` values based on the given `x` coordinate.

    Parameters
    ----------
    x_values : numpy.ndarray
        1D array of `x` coordinate values in ascending order.
    y_values : numpy.ndarray
        1D array of `y` values corresponding to each `x` coordinate in `x_values`.
    x : float
        Target `x` coordinate for interpolation.

    Returns
    -------
    float
        Interpolated `y` value at the specified `x` point.

    Notes
    -----
    This function uses linear interpolation to estimate the `y` value at the given `x` coordinate.
    The function assumes `x_values` are in ascending order. Boundary cases are handled by clamping
    the interpolation interval to the edges of the `x_values` array if `x` is outside the range.
    """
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
    """
    Computes the aperture statistics filter function \( \hat{u}(\eta) = 0.5 \cdot \eta^2 \cdot \exp(-0.5 \cdot \eta^2) \).
    This is the aperture filter from Crittenden 2002

    Parameters
    ----------
    eta : float or numpy.ndarray
        Input value(s) for the function. Corresponds to theta_ap * ell. dimensionless

    Returns
    -------
    float or numpy.ndarray
        The result of \( \hat{u}(\eta) \) computed for the given `eta`.

    """
    tmp = 0.5 * eta**2
    return tmp * np.exp(-tmp)


@njit
def integrand_Map3_helper(ell1, ell2, phi, theta1, theta2, theta3, bkappas, ell1_values, ell2_values, phi_values):
    """
    Computes the integrand for the third-order aperture mass statistic (Map3) using 
    trilinear interpolation on a 3D grid of `bkappa` values.

    Parameters
    ----------
    ell1 : float
        The first angular frequency value.
    ell2 : float
        The second angular frequency value.
    phi : float
        Angle between `ell1` and `ell2`, in radians.
    theta1 : float
        First aperture radius, in radians.
    theta2 : float
        Second aperture radius, in radians.
    theta3 : float
        Third aperture radius, in radians
    bkappas : numpy.ndarray
        3D grid of `bkappa` values defined over (`ell1`, `ell2`, `phi`) coordinates.
    ell1_values : numpy.ndarray
        1D array of available `ell1` values in `bkappas`.
    ell2_values : numpy.ndarray
        1D array of available `ell2` values in `bkappas`.
    phi_values : numpy.ndarray
        1D array of available `phi` values in `bkappas`.

    Returns
    -------
    float
        The computed value of the Map3 integrand for the given parameters.

    Notes
    -----
    This function applies trilinear interpolation to estimate `bkappa` at (`ell1`, `ell2`, `phi`) 
    and then calculates the integrand by multiplying interpolated `bkappa` with scaled values of `uHat` 
    functions for each aperture radius. The function is optimized with `@njit` for performance.
    """


    ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))

    # Interpolate bkappa
    bk=custom_interpolate(ell1_values, ell2_values, phi_values, bkappas, ell1, ell2, phi)

    return ell1 * ell2 * bk * uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)


@njit
def integrand_Map2_helper(ell, theta, pkappas, ell_values):
    """
    Computes the integrand for the second-order aperture mass statistic (Map2) using 
    linear interpolation on a 1D grid of `pkappa` values.

    Parameters
    ----------
    ell : float
        Angular frequency value.
    theta : float
        Aperture radius in radians
    pkappas : numpy.ndarray
        1D array of `pkappa` values corresponding to each `ell` in `ell_values`.
    ell_values : numpy.ndarray
        1D array of `ell` values associated with `pkappas`.

    Returns
    -------
    float
        The computed value of the Map2 integrand for the given parameters.

    Notes
    -----
    This function linearly interpolates `pkappa` at the specified `ell` value and 
    calculates the integrand as the square of `uHat(ell * theta)` scaled by `pkappa`.
    The function is optimized with `@njit` for performance.
    """


    # Interpolate bkappa
    pk = custom_interpolate_1d(ell_values, pkappas, ell)    

    return ell **2 * pk * uHat(ell * theta) **2



class apertureStatistics:
    """
    Computes aperture mass statistics, including second-order (Map2) and third-order (Map3) statistics,
    using precomputed bispectrum and power spectrum data on configurable grids. Supports calculations 
    for multiple tomography bins and can account for intrinsic alignments.

    Parameters
    ----------
    limber : object
        An instance of a Limber class that provides bispectrum and power spectrum computations.
    precomputeBispectra : bool, optional, default=True
        Whether to precompute bispectra on a specified grid for all tomography combinations.
    precomputePowerspectra : bool, optional, default=True
        Whether to precompute power spectra on a specified grid for all tomography combinations.

    Attributes
    ----------
    limber : object
        Reference to the provided Limber instance.
    Ntomos : int
        Number of tomography bins in the analysis.
    calculateIA : bool
        Whether intrinsic alignments are considered in the calculations.
    bkappas : dict
        Precomputed bispectrum values for each tomography combination.
    pkappas : dict
        Precomputed power spectrum values for each tomography combination.
    ell1_values, ell2_values, phi_values : numpy.ndarray
        Grid values used for bispectrum interpolation.
    ell_values : numpy.ndarray
        Grid values used for power spectrum interpolation.
    """

    def __init__(self, limber, precomputeBispectra=True, precomputePowerspectra=True) -> None:
        """
        Initializes apertureStatistics, setting up tomography bin configurations and 
        optionally precomputing bispectrum and power spectrum grids.
        """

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
        """
        Precomputes the bispectrum (bkappa) on a 3D grid for all unique tomography combinations.

        Parameters
        ----------
        ell1_range : list, optional, default=[1, 20000]
            Range of `ell1` values for bispectrum grid.
        ell2_range : list, optional, default=[1, 20000]
            Range of `ell2` values for bispectrum grid.
        phi_range : list, optional, default=[0, 2*np.pi]
            Range of `phi` values for bispectrum grid. In radians.

        Notes
        -----
        Saves the computed `bkappa` grids in the `bkappas` dictionary, keyed by tomography combination.
        """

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
        """
        Computes the bispectrum grid for a specific tomography combination.

        Parameters
        ----------
        ell1_values : numpy.ndarray
            1D array of `ell1` values for the grid.
        ell2_values : numpy.ndarray
            1D array of `ell2` values for the grid.
        phi_values : numpy.ndarray
            1D array of `phi` values for the grid. In radians.
        tomo1, tomo2, tomo3 : int
            Tomography bin indices.

        Returns
        -------
        numpy.ndarray
            3D array of computed `bkappa` values for the specified tomography combination.
        """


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
        """
        Calculates the integrand for the third-order aperture mass (Map3) statistic.

        Parameters
        ----------
        ell1 : float
            First angular frequency.
        ell2 : float
            Second angular frequency.
        phi : float
            Angle between `ell1` and `ell2`. In Radians.
        theta1, theta2, theta3 : float
            Aperture radii.
        tomo1, tomo2, tomo3 : int
            Tomography bin indices.

        Returns
        -------
        float
            The value of the Map3 integrand at the specified inputs.
        """

        combi=f"{tomo1}-{tomo2}-{tomo3}"

        return integrand_Map3_helper(ell1, ell2, phi, theta1, theta2, theta3, self.bkappas[combi], 
                                     self.ell1_values, self.ell2_values, self.phi_values)


    def Map3(self, theta1, theta2, theta3, tomo1=0, tomo2=0, tomo3=0):
        """
        Computes the third-order aperture mass statistic (Map3) by integrating the bispectrum.

        Parameters
        ----------
        theta1, theta2, theta3 : float
            Aperture radii in radians.
        tomo1, tomo2, tomo3 : int, optional
            Tomography bin indices, default is 0.

        Returns
        -------
        float
            Computed value of the Map3 statistic for the specified apertures and tomography bins.
        """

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
            for tomo2 in range(tomo1, self.Ntomos):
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


    def integrand_Map2(self, ell, theta, tomo1, tomo2):
        """
        Calculates the integrand for the second-order aperture mass (Map2) statistic.

        Parameters
        ----------
        ell : float
            Angular frequency.
        theta : float
            Aperture radius in radians.
        tomo1, tomo2 : int
            Tomography bin indices.

        Returns
        -------
        float
            The value of the Map2 integrand at the specified inputs.
        """
        combi=f"{tomo1}-{tomo2}"

        return integrand_Map2_helper(ell, theta, self.pkappas[combi], self.ell_values)


    def Map2(self, theta, tomo1, tomo2):
        """
        Calculates the second-order aperture mass (Map2) statistic.

        Parameters
        ----------
        theta : float
            Aperture radius in radians.
        tomo1, tomo2 : int
            Tomography bin indices.

        Returns
        -------
        float
            The value of the Map2 at the specified inputs.
        """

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