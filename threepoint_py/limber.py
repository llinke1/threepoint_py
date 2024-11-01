import numpy as np
from scipy.interpolate import interp1d
import scipy.integrate as integrate
from .constants import *  # Import constants from a local module
import warnings

class limber:
    def __init__(self, cosmo, nzs, AIA=None, eta=0.0):
        self.cosmo = cosmo  # Cosmological model object
        self.Ntomo = len(nzs) - 1  # Number of tomographic bins

        # Precompute lensing efficiency functions and source distributions
        self.gs = self.calculateGs(nzs)
        self.ps = self.calculatePs(nzs)

        self.zmax = nzs[0, -1]  # Maximum redshift
        self.zmin = nzs[0, 0]   # Minimum redshift

        self.AIA = AIA  # Amplitude of intrinsic alignment
        self.eta = eta  # Redshift evolution parameter for IA (not used here)

    def calculateGs(self, nzs):
        """
        Calculate the lensing efficiency functions for each tomographic bin.
        """
        zs = nzs[0]  # Redshift array
        n_redshift_bins = len(zs)
        dz = (zs[-1] - zs[0]) / n_redshift_bins  # Redshift step size

        f_K_array = self.cosmo.fk(zs)        # Comoving distance to redshift zs
        f_K_array_inv = 1.0 / f_K_array      # Inverse of comoving distance

        gs = []  # List to store lensing efficiency functions

        for i in range(self.Ntomo):
            nz = nzs[i + 1]                 # Redshift distribution for tomographic bin i
            norm = np.sum(nz) * dz          # Normalize the distribution
            nz /= norm
            g_array = np.zeros(n_redshift_bins)  # Initialize lensing efficiency array

            for j in range(n_redshift_bins):
                # Compute the integral for the lensing efficiency
                f_K_diff = f_K_array[j:] - f_K_array[j]
                nz_znow = nz[j:]

                integrand = nz_znow * f_K_diff * f_K_array_inv[j:]
                trapezoidal_sum = np.sum(integrand) - 0.5 * (integrand[0] + integrand[-1])

                g_array[j] = trapezoidal_sum * dz  # Lensing efficiency at redshift z_j

            # Create an interpolating function for g(z)
            gs.append(interp1d(zs, g_array, fill_value=(0, 0), bounds_error=False))
        return gs

    def calculatePs(self, nzs):
        """
        Calculate the source distribution functions for each tomographic bin.
        """
        zs = nzs[0]  # Redshift array
        n_redshift_bins = len(zs)
        dz = (zs[-1] - zs[0]) / n_redshift_bins  # Redshift step size

        ps = []  # List to store source distribution functions
        for i in range(self.Ntomo):
            nz = nzs[i + 1]                 # Redshift distribution for tomographic bin i
            norm = np.sum(nz) * dz          # Normalize the distribution
            nz /= norm
            # Create an interpolating function for p(z)
            ps.append(interp1d(zs, nz, fill_value=(0, 0), bounds_error=False))
        return ps

    def integrand_bkappa(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrand for the convergence bispectrum (bkappa) term.
        """
        if z < 1e-7:
            return 0  # Avoid division by zero at z = 0
        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0  # Avoid division by zero for small ell
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomographic bins you want!")

        # Lensing efficiency functions evaluated at redshift z
        g1 = self.gs[tomo1](z)
        g2 = self.gs[tomo2](z)
        g3 = self.gs[tomo3](z)
        f_K = self.cosmo.fk(z)  # Comoving distance to redshift z
        dchi_dz = self.cosmo.Einv(z) * c_over_H0  # Derivative of comoving distance with respect to redshift

        # Pre-factors involving cosmological parameters
        pre1 = (3 / 2) / c_over_H0**2 * self.cosmo.OmM * (1 + z) * g1
        pre2 = (3 / 2) / c_over_H0**2 * self.cosmo.OmM * (1 + z) * g2
        pre3 = (3 / 2) / c_over_H0**2 * self.cosmo.OmM * (1 + z) * g3

        # Matter bispectrum evaluated at the corresponding scales and redshift
        bispec = self.cosmo.bispec(ell1 / f_K, ell2 / f_K, ell3 / f_K, z)

        # Return the integrand value
        return pre1 * pre2 * pre3 / f_K * dchi_dz * bispec

    def integrand_bggi(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrand for the mixed (GGI) bispectrum term involving intrinsic alignments.
        """
        if self.AIA is None:
            raise ValueError("Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        if z < 1e-7 or (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0  # Avoid division by zero
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomographic bins you want!")

        # Lensing efficiency functions and source distribution evaluated at redshift z
        g1 = self.gs[tomo1](z)
        g2 = self.gs[tomo2](z)
        p3 = self.ps[tomo3](z)
        f_K = self.cosmo.fk(z)  # Comoving distance

        # Pre-factors for the GGI term
        pre1 = (3 / 2) / c_over_H0**2 * self.cosmo.OmM * (1 + z) * g1
        pre2 = (3 / 2) / c_over_H0**2 * self.cosmo.OmM * (1 + z) * g2
        pre3 = p3 / f_K

        # Intrinsic alignment factor
        D = self.cosmo.D1(z)  # Linear growth factor
        rho = self.cosmo.om_m_of_z(z) * rho_critical  # Matter density at redshift z
        fIA = -self.AIA * C1 * rho / D  # Intrinsic alignment amplitude

        # Matter bispectrum with intrinsic alignment factor
        bispec = fIA * self.cosmo.bispec(ell1 / f_K, ell2 / f_K, ell3 / f_K, z)

        # Return the integrand value
        return pre1 * pre2 * pre3 / f_K * bispec

    def integrand_bgii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrand for the mixed (GII) bispectrum term involving intrinsic alignments.
        """
        if self.AIA is None:
            raise ValueError("Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        if z < 1e-7 or (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomographic bins you want!")

        # Lensing efficiency function and source distributions evaluated at redshift z
        g1 = self.gs[tomo1](z)
        p2 = self.ps[tomo2](z)
        p3 = self.ps[tomo3](z)
        f_K = self.cosmo.fk(z)  # Comoving distance
        dchi_dz = self.cosmo.Einv(z) * c_over_H0  # Derivative of comoving distance

        # Pre-factors for the GII term
        pre1 = (3 / 2) / c_over_H0**2 * self.cosmo.OmM * (1 + z) * g1
        pre2 = p2 / f_K
        pre3 = p3 / f_K

        # Intrinsic alignment factor squared
        D = self.cosmo.D1(z)
        rho = self.cosmo.om_m_of_z(z) * rho_critical
        fIA = -self.AIA * C1 * rho / D

        # Matter bispectrum with squared intrinsic alignment factor
        bispec = fIA**2 * self.cosmo.bispec(ell1 / f_K, ell2 / f_K, ell3 / f_K, z)

        # Return the integrand value
        return pre1 * pre2 * pre3 / f_K / dchi_dz * bispec

    def integrand_biii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrand for the intrinsic alignment (III) bispectrum term.
        """
        if self.AIA is None:
            raise ValueError("Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        if z < 1e-7 or (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomographic bins you want!")

        # Source distributions evaluated at redshift z
        p1 = self.ps[tomo1](z)
        p2 = self.ps[tomo2](z)
        p3 = self.ps[tomo3](z)
        f_K = self.cosmo.fk(z)  # Comoving distance
        dchi_dz = self.cosmo.Einv(z) * c_over_H0

        # Pre-factors for the III term
        pre1 = p1 / f_K
        pre2 = p2 / f_K
        pre3 = p3 / f_K

        # Intrinsic alignment factor cubed
        D = self.cosmo.D1(z)
        rho = self.cosmo.om_m_of_z(z) * rho_critical
        fIA = -self.AIA * C1 * rho / D

        # Matter bispectrum with cubed intrinsic alignment factor
        bispec = fIA**3 * self.cosmo.bispec(ell1 / f_K, ell2 / f_K, ell3 / f_K, z)

        # Return the integrand value
        return pre1 * pre2 * pre3 / f_K / dchi_dz**2 * bispec

    def bkappa(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Compute the convergence bispectrum term by integrating over redshift.
        """
        return integrate.quad(
            self.integrand_bkappa,
            self.zmin,
            self.zmax,
            args=(ell1, ell2, ell3, tomo1, tomo2, tomo3),
            epsrel=epsrel
        )[0]

    def bggi(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Compute the GGI bispectrum term involving intrinsic alignments.
        """
        return integrate.quad(
            self.integrand_bggi,
            self.zmin,
            self.zmax,
            args=(ell1, ell2, ell3, tomo1, tomo2, tomo3),
            epsrel=epsrel
        )[0]

    def bgii(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Compute the GII bispectrum term involving intrinsic alignments.
        """
        return integrate.quad(
            self.integrand_bgii,
            self.zmin,
            self.zmax,
            args=(ell1, ell2, ell3, tomo1, tomo2, tomo3),
            epsrel=epsrel
        )[0]

    def biii(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Compute the III bispectrum term involving intrinsic alignments.
        """
        return integrate.quad(
            self.integrand_biii,
            self.zmin,
            self.zmax,
            args=(ell1, ell2, ell3, tomo1, tomo2, tomo3),
            epsrel=epsrel
        )[0]

    def bispectrum_projected(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Compute the total projected bispectrum, including intrinsic alignment terms.
        """
        # Start with the convergence bispectrum
        result = self.bkappa(ell1, ell2, ell3, tomo1, tomo2, tomo3)

        if self.AIA is None:
            # Warn if intrinsic alignment model is not set
            warnings.warn("IA model is not set, so no IA is assumed right now")
        elif self.AIA != 0:
            # Add mixed intrinsic alignment terms (GGI and GII)
            result += self.bggi(ell1, ell2, ell3, tomo1, tomo2, tomo3)
            result += self.bggi(ell1, ell2, ell3, tomo3, tomo1, tomo2)
            result += self.bggi(ell1, ell2, ell3, tomo2, tomo3, tomo1)

            result += self.bgii(ell1, ell2, ell3, tomo1, tomo2, tomo3)
            result += self.bgii(ell1, ell2, ell3, tomo3, tomo1, tomo2)
            result += self.bgii(ell1, ell2, ell3, tomo2, tomo3, tomo1)

            # Add pure intrinsic alignment term (III)
            result += self.biii(ell1, ell2, ell3, tomo1, tomo2, tomo3)
        else:
            # If AIA is zero, no intrinsic alignment terms are added
            pass
        return result
