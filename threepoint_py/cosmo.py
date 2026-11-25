"""Background and matter power spectra from cloelib (CAMB backend), splined.
"""
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from cloelib.cosmology.camb_cosmology import (
    CAMBBackground,
    CAMBLinearPerturbations,
    CAMBNonLinearPerturbations,
)


class cosmology_cloelib:
    """Growth factor, comoving distance and linear/non-linear P(k, z) from cloelib, splined.

    Flat w0waCDM; sigma8 is matched by rescaling A_s. The splines cover 0 <= z <= zmax and
    kmin <= k <= kmax; outside that range a ValueError is raised.

    Args:
        h, sigma8, OmB, OmC, nS, w, wa: cosmological parameters (Omega_k = 0).
        mnu: total neutrino mass [eV], one massive species if > 0.
        zmax, nz: redshift grid of the splines (CAMB accepts at most ~150 redshifts).
        kmin, kmax, nk: wavenumber grid of the P(k) splines [h/Mpc].
        nonlinear_model: CAMB halofit_version, e.g. 'mead2020' (HMcode2020, no feedback)
            or 'takahashi' (halofit, Takahashi+ 2012).
        k_growth: wavenumber [1/Mpc] at which the growth factor is read off.
    """

    def __init__(self, h=0.7, sigma8=0.8, OmB=0.05, OmC=0.25, nS=0.96, w=-1.0, wa=0.0, mnu=0.0,
                 zmax=3.0, nz=100, kmin=1e-4, kmax=100.0, nk=500,
                 nonlinear_model='mead2020', k_growth=1e-2):
        self.h, self.sigma8, self.OmB, self.OmC, self.nS = h, sigma8, OmB, OmC, nS
        self.w, self.wa, self.mnu = w, wa, mnu
        self.OmM = OmB + OmC

        pars = dict(H0=100 * h, Omega_b0=OmB, Omega_cdm0=OmC, Omega_k0=0.0, As=2.1e-9, ns=nS,
                    mnu=mnu, N_mnu=1 if mnu > 0 else 0, w0=w, wa=wa, gamma_MG=0.0)
        # Linear P(k) is proportional to A_s, so one rescaling gives the requested sigma8
        s8 = CAMBLinearPerturbations(CAMBBackground(**pars), np.array([0.0])).sigma8_0()
        pars['As'] *= (sigma8 / s8)**2
        self.As = pars['As']

        self.z = np.linspace(0.0, zmax, nz)
        self.k = np.geomspace(kmin, kmax, nk)  # h/Mpc
        k_mpc = self.k * h  # cloelib works in 1/Mpc and Mpc^3

        bg = CAMBBackground(**pars)
        lin = CAMBLinearPerturbations(bg, self.z)
        self.sigma8_camb = float(lin.sigma8_0())
        D = lin.growth_factor(self.z, np.array([k_growth]))[:, 0]
        pk_lin = lin.matter_power_spectrum(self.z, k_mpc) * h**3
        nonlin = CAMBNonLinearPerturbations(bg, lin, self.z, nonlinear_model=nonlinear_model)
        pk_nl = nonlin.matter_power_spectrum(self.z, k_mpc) * h**3
        chi = bg.comoving_distance(self.z) * h

        self._D = CubicSpline(self.z, D)
        self._chi = CubicSpline(self.z, chi)
        self._lnpk_lin = RectBivariateSpline(self.z, np.log(self.k), np.log(pk_lin))
        self._lnpk_nl = RectBivariateSpline(self.z, np.log(self.k), np.log(pk_nl))

    def growth_factor(self, z):
        """Linear growth factor D(z), normalised to D(0) = 1."""
        return self._D(self._in_range(z, self.z, 'z'))

    def comoving_distance(self, z):
        """Comoving distance chi(z) [Mpc/h] (equal to f_K(z) for a flat universe)."""
        return self._chi(self._in_range(z, self.z, 'z'))

    def pk_lin(self, k, z):
        """Linear matter P(k, z) [(Mpc/h)^3], k in h/Mpc; k and z broadcast against each other."""
        return self._pk(self._lnpk_lin, k, z)

    def pk_nl(self, k, z):
        """Non-linear matter P(k, z) [(Mpc/h)^3], k in h/Mpc; k and z broadcast against each other."""
        return self._pk(self._lnpk_nl, k, z)

    def _pk(self, spline, k, z):
        z, k = np.broadcast_arrays(self._in_range(z, self.z, 'z'), self._in_range(k, self.k, 'k'))
        return np.exp(spline.ev(z, np.log(k)))

    @staticmethod
    def _in_range(x, grid, name):
        x = np.asarray(x, dtype=float)
        if np.any(x < grid[0]) or np.any(x > grid[-1]):
            raise ValueError(f'{name} outside the spline range [{grid[0]:g}, {grid[-1]:g}]')
        return x