"""Background and matter power spectra from cloelib (CAMB backend), splined with interpax (JAX).
"""
import numpy as np
import jax
import jax.numpy as jnp
import interpax
from cloelib.cosmology.camb_cosmology import (
    CAMBBackground,
    CAMBLinearPerturbations,
    CAMBNonLinearPerturbations,
)

jax.config.update('jax_enable_x64', True)


class cosmology_cloelib:
    """Growth factor, comoving distance and linear/non-linear P(k, z) from cloelib, splined.

    Flat w0waCDM; sigma8 is matched by rescaling A_s, and OmM = OmB + OmC + Omega_nu includes massive neutrinos.
    The splines (interpax, C2 cubic) cover 0 <= z <= zmax and kmin <= k <= kmax; z outside that range or k > kmax
    raise a ValueError, and below kmin P(k) is continued as P(kmin) (k / kmin)^n_s. All methods return JAX arrays
    and work inside jax.jit and jax.grad; there the range cannot be checked and values outside it come out as NaN.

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
                 zmin=0.001, zmax=3.0, nz=100, kmin=1e-4, kmax=100.0, nk=500,
                 nonlinear_model='mead2020', k_growth=1e-2):
        self.h, self.sigma8, self.OmB, self.OmC, self.nS = h, sigma8, OmB, OmC, nS
        self.w, self.wa, self.mnu = w, wa, mnu

        pars = dict(H0=100 * h, Omega_b0=OmB, Omega_cdm0=OmC, Omega_k0=0.0, As=2.1e-9, ns=nS,
                    mnu=mnu, N_mnu=1 if mnu > 0 else 0, w0=w, wa=wa, gamma_MG=0.0)
        # Linear P(k) is proportional to A_s, so one rescaling gives the requested sigma8
        s8 = CAMBLinearPerturbations(CAMBBackground(**pars), np.array([0.0])).sigma8_0()
        pars['As'] *= (sigma8 / s8)**2
        self.As = pars['As']

        self.zmin, self.zmax = zmin, zmax
        self.z = np.linspace(zmin, zmax, nz)
        self.k = np.geomspace(kmin, kmax, nk)  # h/Mpc
        k_mpc = self.k * h  # cloelib works in 1/Mpc and Mpc^3

        bg = CAMBBackground(**pars)
        self.OmM = float(bg.Omega_m(np.array([0.0]))[0])  # with massive neutrinos, as in the lensing kernel
        lin = CAMBLinearPerturbations(bg, self.z)
        self.sigma8_camb = float(lin.sigma8_0())
        D = lin.growth_factor(self.z, np.array([k_growth]))[:, 0]
        pk_lin = lin.matter_power_spectrum(self.z, k_mpc) * h**3
        nonlin = CAMBNonLinearPerturbations(bg, lin, self.z, nonlinear_model=nonlinear_model)
        pk_nl = nonlin.matter_power_spectrum(self.z, k_mpc) * h**3
        chi = bg.comoving_distance(self.z) * h
        dchi_dz = h / bg.hubble_parameter(self.z, units='1/Mpc')  # c / H(z)

        self._D = interpax.Interpolator1D(self.z, D, method='cubic2', extrap=0.)
        self._chi = interpax.Interpolator1D(self.z, chi, method='cubic2', extrap=0.)
        self._dchi_dz = interpax.Interpolator1D(self.z, dchi_dz, method='cubic2', extrap=0.)
        self._lnpk_lin = interpax.Interpolator2D(self.z, np.log(self.k), np.log(pk_lin), method='cubic2', extrap=-30.)
        self._lnpk_nl = interpax.Interpolator2D(self.z, np.log(self.k), np.log(pk_nl), method='cubic2', extrap=-30.)

    def growth_factor(self, z):
        """Linear growth factor D(z), normalised to D(0) = 1."""
        return self._eval(self._D, self._in_range(z, self.z, 'z'))

    def comoving_distance(self, z):
        """Comoving distance chi(z) [Mpc/h] (equal to f_K(z) for a flat universe)."""
        return self._eval(self._chi, self._in_range(z, self.z, 'z'))

    def dchi_dz(self, z):
        """dchi/dz = c / H(z) [Mpc/h]."""
        return self._eval(self._dchi_dz, self._in_range(z, self.z, 'z'))

    def pk_lin(self, k, z):
        """Linear matter P(k, z) [(Mpc/h)^3], k in h/Mpc; k and z broadcast against each other."""
        return self._pk(self._lnpk_lin, k, z)

    def pk_nl(self, k, z):
        """Non-linear matter P(k, z) [(Mpc/h)^3], k in h/Mpc; k and z broadcast against each other."""
        return self._pk(self._lnpk_nl, k, z)

    def _pk(self, spline, k, z):
        # below kmin: primordial slope P(kmin) (k / kmin)^n_s (cloelib's own extrapolation there is wrong)
        # k = self._in_range(k, self.k, 'k', check_low=False)
        z, k = jnp.broadcast_arrays(self._in_range(z, self.z, 'z'), k)
        kc = jnp.maximum(k, self.k[0])
        lnp = spline(z.ravel(), jnp.log(kc).ravel()).reshape(k.shape)
        return jnp.exp(lnp) * (k / kc)**self.nS

    @staticmethod
    def _eval(spline, x):
        return spline(x.ravel()).reshape(x.shape)

    @staticmethod
    def _in_range(x, grid, name, check_low=True):
        x = jnp.asarray(x, dtype=float)
        if not isinstance(x, jax.core.Tracer):  # concrete input: check; traced (jit, grad): NaN outside
            xn = np.asarray(x)
            if np.any(xn > grid[-1]) or (check_low and np.any(xn < grid[0])):
                raise ValueError(f'{name} outside the spline range [{grid[0]:g}, {grid[-1]:g}]')
        return x
