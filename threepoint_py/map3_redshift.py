"""Redshift integral of the z-dependent aperture statistic for one source n(z), in JAX (interpax interpolation).

<Map^3>(theta) = int dz w(z) <Map^3>(theta, z), with <Map^3>(theta, z) computed beforehand (integration_temp.map3_at_z)
and
(Limber, flat, background from cosmo.cosmology_cloelib)
    w(z)   = dchi/dz W_1 W_2 W_3 / chi^4,   W = W_G for a lensing leg (g), W_I for an IA leg (i)
    W_G(z) = 3/2 Omega_m (H0/c)^2 (1 + z) chi g(z),    g(z) = int dz' n(z') max(0, 1 - chi(z) / chi(z'))
    W_I(z) = f_IA(z) n(z) / (dchi/dz),                f_IA(z) = -C1 rho_crit Omega_m0 / D(z)
The EFT biases carry the IA amplitude in units of C1 rho_crit Omega_m0 / D (b_K ~ 2 A_IA, see bispectra_ia.py).
All three legs share one n(z), which is what the permutation sums in eft_ia_bispectra assume.
"""
import warnings
import jax
import jax.numpy as jnp
import interpax

jax.config.update('jax_enable_x64', True)

C_OVER_H0 = 2997.92458  # c / H0 [Mpc/h]
C1_RHOCRIT = 0.0134  # NLA normalisation C1 rho_crit


@jax.jit
def _lensing_efficiency(chi, zf, chif, nf):
    """g = int dz' n(z') max(0, 1 - chi / chi(z')) on the fine grid zf, for each chi."""
    return jnp.trapezoid(nf * jnp.maximum(0.0, 1 - chi[:, None] / chif), zf, axis=1)


class map3_redshift:
    """<Map^3>(theta) for one source redshift distribution.

    Args:
        cosmo: cosmo.cosmology_cloelib.
        z_nz, nz: source n(z) sampled at z_nz; linearly interpolated, zero outside, normalised here.
        n_fine: points of the fine grid for the lensing efficiency.

    Example:
        eft = eft_ia_bispectra(c, bk=..., bkk=..., bdk=..., bt=...)
        z = np.linspace(0.03, 1.8, 40)
        ggi_z = np.array([map3_at_z(eft.ggi, c, zi, thetas) for zi in z])
        ggi = map3_redshift(c, z_nz, nz).map3(z, ggi_z, 'ggi')
    """

    def __init__(self, cosmo, z_nz, nz, n_fine=2000):
        self.cosmo = cosmo
        self.OmM = cosmo.OmM
        self.z_nz = jnp.asarray(z_nz, dtype=float)
        nz = jnp.asarray(nz, dtype=float)
        self._nz = interpax.Interpolator1D(self.z_nz, nz / jnp.trapezoid(nz, self.z_nz), method='linear', extrap=0.0)
        self._zf = jnp.linspace(max(float(self.z_nz[0]), 1e-4), float(self.z_nz[-1]), n_fine)
        self._chif = cosmo.comoving_distance(self._zf)
        self._nf = self.n_of_z(self._zf)

    def n_of_z(self, z):
        """Normalised source n(z)."""
        return self._nz(jnp.asarray(z, dtype=float))

    def lensing_efficiency(self, z):
        """g(z) = int dz' n(z') max(0, 1 - chi(z) / chi(z'))."""
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        return _lensing_efficiency(self.cosmo.comoving_distance(z), self._zf, self._chif, self._nf)

    def lensing_kernel(self, z):
        """W_G(z) = 3/2 Omega_m (H0/c)^2 (1 + z) chi g(z) [h/Mpc]."""
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        chi = self.cosmo.comoving_distance(z)
        return 1.5 * self.OmM / C_OVER_H0**2 * (1 + z) * chi * self.lensing_efficiency(z)

    def ia_kernel(self, z):
        """W_I(z) = -C1 rho_crit Omega_m0 / D(z) n(z) dz/dchi [h/Mpc]."""
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        c = self.cosmo
        return -C1_RHOCRIT * self.OmM / c.growth_factor(z) * self.n_of_z(z) / c.dchi_dz(z)

    def weight(self, z, term):
        """Line-of-sight weight dchi/dz W_1 W_2 W_3 / chi^4 [(h/Mpc)^6] for term 'ggg', 'ggi', 'gii' or 'iii'."""
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        kernels = {'g': self.lensing_kernel(z), 'i': self.ia_kernel(z)}
        W1, W2, W3 = (kernels[leg] for leg in term)
        return self.cosmo.dchi_dz(z) * W1 * W2 * W3 / self.cosmo.comoving_distance(z)**4

    def map3(self, z, map3_z, term):
        """<Map^3>(theta) = int dz w(z) <Map^3>(theta, z), trapezoid rule over z.

        Args:
            z: redshifts at which map3_z is given; should cover n(z) (and down to z ~ 0 for 'ggg').
            map3_z: <Map^3>(theta, z) from integration_temp.map3_at_z, shape (n_z,) or (n_z, ...).
            term: legs of the bispectrum behind map3_z, 'ggi', 'gii' or 'iii' (g lensing, i IA), or 'ggg'.

        Returns:
            <Map^3>(theta), shape map3_z.shape[1:].
        """
        z = jnp.asarray(z, dtype=float)
        map3_z = jnp.asarray(map3_z, dtype=float)
        lost = float(1 - jnp.trapezoid(self._nf * ((self._zf >= z[0]) & (self._zf <= z[-1])), self._zf))
        if lost > 1e-4 or (term == 'ggg' and z[0] > 0.01):
            warnings.warn(f'z = [{float(z[0]):.3f}, {float(z[-1]):.3f}] does not cover the kernels; '
                          f'n(z) fraction outside: {lost:.1e}')
        w = self.weight(z, term).reshape((-1,) + (1,) * (map3_z.ndim - 1))
        return jnp.trapezoid(w * map3_z, z, axis=0)
