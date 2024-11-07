import numpy as np
import os
from scipy.interpolate import CubicSpline
from scipy.special import j0, jn_zeros
from scipy.special import roots_legendre
from scipy import integrate

from .utility import *
from .constants import *

@njit
def integrand_En_helper(ell, pkappas, ell_values, W):
    pk = custom_interpolate_1d(ell_values, pkappas, ell)

    return ell * pk * W

class cosebis:
    def __init__(self, thMin: float, thMax: float, nMax: int, 
                 limber : object, cosebitype="log",
                 fileWs="None", fileTs="None", 
                 folderRootsNorms="None"):
        
        self.thMin=thMin
        self.thMax=thMax
        self.nMax=nMax
        self.cosebitype=cosebitype

        self.thMinRad=np.deg2rad(thMin/60)
        self.thMaxRad=np.deg2rad(thMax/60)

        self.ellMin=1
        self.ellMax=100*np.pi*self.nMax/self.thMaxRad

        self.limber=limber

        if self.nMax>20:
            raise ValueError("I only have the roots and norm for the COSEBI filter functions for n <= 20")
        
        if self.cosebitype!="log":
            raise NotImplementedError("Only log cosebis are implemented. Change cosebitype to 'log'")

        if os.path.exists(fileWs):
            print(f"Loading Ws from {fileWs}")
            self.Ws=self.loadWs(fileWs)
        else:
            print(f"File for Ws {fileWs} does not exist. Will calculate Ws.")

            if os.path.exists(fileTs):
                print(f"Loading Ts from {fileTs}")
                self.Ts=self.loadTs(fileTs)
            else:
                print(f"File for Ts {fileTs} does not exist. Will calculate Ts.")
                if (not os.path.exists(folderRootsNorms)):
                    raise FileNotFoundError(f"Could not find folder {folderRootsNorms} for T roots and norms. Please provide this folder!")
                
                self.calculateTs(folderRootsNorms, filenameTs=fileTs)
                print("Finished calculating Ts")
            
            print("Calculating Ws")
            self.calculateWs(filenameWs=fileWs)
            print("Finished calculating Ts")

        print("Precomputing projected powerspectrum")
        self.precompute_pkappa_allTomos()

    def readTRootsNorms(self, folderRootsNorms):
        fn_norms=f"{folderRootsNorms}/Normalization_{self.thMin:.2f}-{self.thMax:.2f}.table"

        self.Tnorms=readTableFile(fn_norms)

        fn_roots=f"{folderRootsNorms}/Root_{self.thMin:.2f}-{self.thMax:.2f}.table"

        self.Troots=readTableFile(fn_roots)


    def calculateTs(self, folderRootsNorms, filenameTs="None"):

        self.readTRootsNorms(folderRootsNorms)

        thetas_rad=np.geomspace(self.thMinRad, self.thMaxRad, 10000, dtype=np.longdouble)
        zs=np.log(thetas_rad/self.thMinRad)
        self.Ts={}

        for n in range(1, self.nMax):
            roots=self.Troots[n]
            norm=self.Tnorms[n]

            t=norm*np.ones_like(thetas_rad)
            for i in range(0, n+1):
                t*=(zs-roots[i])
            

            self.Ts[n]=CubicSpline(thetas_rad, t)

        if filenameTs!="None":
            self.saveTs(filenameTs)



    def saveTs(self, filenameTs):
        save_splines(self.Ts, filenameTs)

    def loadTs(self, filenameTs):
        self.Ts=load_splines(filenameTs)



    def calculateSingleW(self, ell, n, n_intervals=100):
        """
        Calculates W_n(ell) = ∫_thetamin^thetamax dtheta T_n(theta) * J0(ell * theta)
    
        Parameters:
        - ell (float): The ell value.
        - n (int): Order
        - n_intervals (int, optional): Number of intervals for Gaussian quadrature (for small ell). Defaults to 100
        
        Returns:
        - float: The calculated integral W(ell).
        """

        # Step 1: Define the integration function for a single interval
        def integrate_interval(x0, x1, ell, T_spline, n_points=n_intervals//10):
            """
            Integrate over a single interval [x0, x1] using Gaussian quadrature.
            """
            # Gaussian quadrature points and weights for n_points
            xi, wi = roots_legendre(n_points)
            
            # Transform xi from [-1, 1] to [x0, x1]
            theta_i = 0.5 * (x1 - x0) * xi + 0.5 * (x1 + x0)
            
            # Calculate the integral for this interval
            integral = np.sum(wi * T_spline(theta_i) * j0(ell * theta_i) * theta_i) * 0.5 * (x1 - x0)
            return integral
        
        l_thresh=np.pi*n/self.thMaxRad # Threshold ell value to switch between methods

        # Step 2: Handle the small-ell case
        if ell < l_thresh:
            # Use a single Gaussian quadrature over the entire range [a, b]
            xi, wi = roots_legendre(n_intervals)
            theta_i = 0.5 * (self.thMaxRad - self.thMinRad) * xi + 0.5 * (self.thMaxRad + self.thMinRad)
            integral = np.sum(wi * self.Ts[n](theta_i) * j0(ell * theta_i) * theta_i) * 0.5 * (self.thMaxRad - self.thMinRad)
            return integral
        # Step 3: Handle the large-ell case with piecewise integration
        else:
            # Find the zeros of J0 to use as integration limits for each interval
            num_roots = int(np.ceil((self.thMaxRad - self.thMinRad) * ell / np.pi))
            j0_zeros = jn_zeros(0, num_roots) / ell  # Scaling roots by ell

            # Only keep zeros within [a, b]
            j0_zeros = j0_zeros[(j0_zeros > self.thMinRad) & (j0_zeros < self.thMaxRad)]
            
            # Integrate over each segment defined by the zeros of J0
            integral = 0.0
            current_thMin = self.thMinRad
            for zero in j0_zeros:
                integral += integrate_interval(current_thMin, zero, ell, self.Ts[n])
                current_thMin = zero
            integral += integrate_interval(current_thMin, self.thMaxRad, ell, self.Ts[n])  # Final segment
            
            return integral


    def calculateWs(self, filenameWs="None"):


        ells=np.geomspace(self.ellMin, self.ellMax, 10000)

        self.Ws={}

        for n in range(1, self.nMax):
            ws=np.zeros_like(ells)

            for i, ell in enumerate(ells):
                ws[i] = self.calculateSingleW(ell, n)

            self.Ws[n] = CubicSpline(ells, ws)

        if filenameWs!="None":
            self.saveWs(filenameWs)


    def saveWs(self, filenameWs):
        save_splines(self.Ws, filenameWs)


    def loadWs(self, filenameWs):
        self.Ws=load_splines(filenameWs)



    def precompute_pkappa_allTomos(self):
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

        self.ell_values = np.logspace(self.ellMin, self.ellMax, 20)  # Logarithmically spaced
        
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


    def integrand_En(self, ell, n, tomo1, tomo2):
        combi=f"{tomo1}-{tomo2}"
        
        return integrand_En_helper(ell, self.pkappas[combi], self.ell_values, self.Ws[n](ell))


    def En(self, n, tomo1, tomo2):
        ellLimits=[self.ellMin, self.ellMax]

        def integrand_wrapper(ell):
            return self.integrand_En(ell, n, tomo1, tomo2)
        
        opts={'epsrel':epsrel, 'limit':15}

        result, error = integrate.nquad(integrand_wrapper, [ellLimits], opts=opts)

        return result
