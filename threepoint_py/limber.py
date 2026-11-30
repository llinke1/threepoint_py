import jax
import jax.numpy as jnp
import numpy as np
import functools

jax.config.update('jax_enable_x64', True)

c_over_H0 = 2997.92458  # c / H0 [Mpc/h], as in map3_redshift
c1_rhocrit = 0.0134  # NLA normalisation C1 rho_crit, as in map3_redshift


def interpolate_previous(z, x_nodes, y_nodes):
    z = jnp.asarray(z)
    index = jnp.clip(jnp.searchsorted(x_nodes, z, side="right") - 1, 0, x_nodes.shape[0] - 1)
    inside = (z >= x_nodes[0]) & (z <= x_nodes[-1])
    return jnp.where(inside, y_nodes[index], 0.0)

def refine_grid(zarr, ninterp):
    """zarr plus ninterp equidistant points (incl. end points) in every interval [zarr[i], zarr[i+1]]."""
    zarr = np.asarray(zarr)
    if ninterp <= 2:
        return zarr
    return np.union1d(np.concatenate([np.linspace(zarr[i], zarr[i + 1], ninterp) for i in range(len(zarr) - 1)]), zarr)


class limber:
    """Lensing and IA kernels of tomographic source distributions and the Limber weights built from them.

    Args:
        cosmo: Instance of cosmology_cloelib
        nzs: list of [zlow, zhigh, nz] lists, one entry per tomographic bin.
        deltaZs: shifts of the n(z), z_true = z - deltaZ, one per bin (default 0).
        ninterp: points (incl. end points) per interval between the steps of p(z) for the g(z) integral.
        zinterp: additional redshifts at which g(z) is tabulated exactly, e.g. the lens-plane redshifts of a
            simulation or the grid on which the weights are evaluated, see calculateGs.
        nz_nodes: where p(z) steps: "zmid" (nz_k on [zmid_k, zmid_{k+1}), interp1d(kind="previous") on the
            bin centres) or "zlow" (histogram, nz_k on [zlow_k, zhigh_k)). Used for ps and gs alike.

    Attributes:
        Ntomo: number of tomographic bins.
        ps, gs: lists of functions p_i(z) (normalised n(z)) and g_i(z) (lensing efficiency), one per bin.
        zmin, zmax: redshift range of cosmo.
    """

    def __init__(self, cosmo, nzs, deltaZs=None, ninterp=5, zinterp=None, nz_nodes="zmid"):
        self.cosmo = cosmo
        self._pref_GG = 1.5 * self.cosmo.OmM / c_over_H0**2

        self.Ntomo = len(nzs)
        self.zmin = self.cosmo.zmin
        self.zmax = self.cosmo.zmax

        # If deltaZs are not given, they are set to zero
        if deltaZs is None:
            deltaZs = jnp.zeros(len(nzs))

        self.nz_nodes = nz_nodes

        # Step functions p_i(z) and lensing efficiencies g_i(z)
        self.ps = self.calculatePs(nzs, deltaZs)
        self.gs = self.calculateGs(nzs, deltaZs, ninterp=ninterp, zinterp=zinterp)

    @staticmethod
    def _step_nodes(zlow, zhigh, nz_nodes):
        if nz_nodes == "zmid":
            return 0.5 * (zlow + zhigh)
        if nz_nodes == "zlow":
            xp = np if isinstance(zlow, np.ndarray) else jnp
            return xp.append(zlow, zhigh[-1])
        raise ValueError(f"nz_nodes '{nz_nodes}' not available. Use 'zmid' or 'zlow'.")

    def calculatePs(self, nzs, deltaZs):
        """
        Normalises the redshift distributions and returns them as step functions (jax).
        nz_nodes="zmid": p_i(z) = nz_k/norm for zmid_k <= z < zmid_{k+1};
        nz_nodes="zlow": nz_k/norm for zlow_k <= z < zhigh_k.
        All nodes are shifted by -deltaZ_i.

        Returns
        -------
        ps : list of functions p(z)
        """
        ps = []

        for i in range(self.Ntomo):
            # Shift to true redshifts
            zlow = jnp.asarray(nzs[i][0]) - deltaZs[i]
            zhigh = jnp.asarray(nzs[i][1]) - deltaZs[i]
            nz = jnp.asarray(nzs[i][2])
            dzs = zhigh - zlow

            # Normalise
            norm = jnp.sum(nz * dzs)
            nz_norm = nz / norm

            # Step-wise constant ("previous") interpolation
            if self.nz_nodes == "zmid":
                zmid = 0.5 * (zlow + zhigh)
                ps.append(functools.partial(self._p_of_z, zmid=zmid, nz_norm=nz_norm))
            else:
                znodes = self._step_nodes(zlow, zhigh, self.nz_nodes)
                ps.append(functools.partial(self._p_of_z, zmid=znodes, nz_norm=jnp.append(nz_norm, 0.)))

        return ps

    @staticmethod
    def _p_of_z(z, zmid, nz_norm):
        return interpolate_previous(z, zmid, nz_norm)

    @staticmethod
    def _g_of_z(z, z_tab, g_tab):
        return jnp.interp(z, z_tab, g_tab, left=g_tab[0], right=0.)

    def calculateGs(self, nzs, deltaZs, ninterp=5, zinterp=None):
        """
        Computes the lensing efficiencies g_i(z) with the step functions p_i.

        The z'-integral over p_i(z')(1 - chi(z)/chi(z')) runs over a grid with ninterp points (incl. end points) 
        between consecutive step positions of p_i.
        g_i is tabulated on the refined grid (union with zinterp) and linearly interpolated.

        Returns
        -------
        gs : list of functions g(z)
        """
        gs = []

        for i in range(self.Ntomo):
            # Step positions of p_i (bin centers or edges) and refined grid
            znodes = self._step_nodes(nzs[i][0], nzs[i][1], self.nz_nodes)
            zarr_int = refine_grid(znodes, ninterp)

            # Redshifts at which g is tabulated
            znodes = self._step_nodes(np.asarray(nzs[i][0]), np.asarray(nzs[i][1]), self.nz_nodes)
            z_tab = np.union1d(zarr_int, [self.zmin] if zinterp is None else np.append(np.atleast_1d(zinterp), self.zmin))
            z_tab = jnp.asarray(z_tab[(z_tab >= self.zmin) & (z_tab <= self.zmax)])

            # Sub-intervals of the z'-integral, shifted like p_i
            z_edges = jnp.clip(jnp.asarray(zarr_int) - deltaZs[i], self.zmin, self.zmax)
            z_low_sub, z_high_sub = z_edges[:-1], z_edges[1:]
            p_sub = self.ps[i](0.5 * (z_low_sub + z_high_sub))

            # Overlap of every sub-interval with [z_tab_j, zmax] and its midpoint
            overlap_low = jnp.maximum(z_low_sub[None, :], z_tab[:, None])
            width = jnp.clip(z_high_sub[None, :] - overlap_low, 0.0)
            z_mid_overlap = 0.5 * (overlap_low + z_high_sub[None, :])

            chi_tab = self.cosmo.comoving_distance(z_tab)
            chi_sub = self.cosmo.comoving_distance(z_mid_overlap)
            chi_sub = jnp.where(width > 0, chi_sub, chi_tab[:, None])
            g_tab = jnp.sum(width * p_sub[None, :] * (1 - chi_tab[:, None] / chi_sub), axis=1)

            gs.append(functools.partial(self._g_of_z, z_tab=z_tab, g_tab=g_tab))

        return gs

    #  Kernels 
    def _check_tomos(self, *tomos):
        if any(tomo >= self.Ntomo for tomo in tomos):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

    def _distances(self, z):
        """chi(z) (set to 1 where it vanishes), dchi/dz and the mask of redshifts where the weights are set to 0."""
        f_K = self.cosmo.comoving_distance(z)
        dchi_dz = self.cosmo.dchi_dz(z)
        mask = (z < 1e-7) | (f_K <= 0)
        return jnp.where(mask, 1.0, f_K), dchi_dz, mask

    @staticmethod
    def _as_input(z):
        scalar_input = jnp.ndim(z) == 0
        return jnp.atleast_1d(jnp.asarray(z, dtype=float)), scalar_input

    def lensing_prefactor(self, z, tomo):
        """3/2 Omega_m (H0/c)^2 (1+z) g_tomo(z) = W_G(z) / chi(z) [(h/Mpc)^2]."""
        return self._pref_GG * (1 + z) * self.gs[tomo](z)

    def lensing_kernel(self, z, tomo):
        """W_G(z) = 3/2 Omega_m (H0/c)^2 (1 + z) chi g_tomo(z) [h/Mpc]."""
        return self.lensing_prefactor(z, tomo) * self.cosmo.comoving_distance(z)

    def ia_kernel(self, z, tomo):
        """W_I(z) = -C1 rho_crit Omega_m0 / D(z) n(z) dz/dchi [h/Mpc]."""
        return -c1_rhocrit * self.cosmo.OmM * self.ps[tomo](z) / self.cosmo.dchi_dz(z) / self.cosmo.growth_factor(z)

    #  Bispectrum weights
    def prefactor_bispectrum(self, z, term, tomo1, tomo2, tomo3):
        """Limber weight dchi/dz W_1 W_2 W_3 / chi^4 [(h/Mpc)^6] of the bispectrum term T with legs `term`.

        Args:
            z: redshift(s) within [zmin, zmax].
            term: three letters, 'g' (lensing, W_G) or 'i' (intrinsic alignment, W_I), one per leg,
                e.g. 'ggg', 'igg', 'gig', 'ggi', 'gii', 'igi', 'iig', 'iii'.
            tomo1, tomo2, tomo3: tomographic bins of the three legs.

        Returns:
            Limber weight.
        """
        z, scalar_input = self._as_input(z)
        if len(term) != 3 or set(term) - {"g", "i"}:
            raise ValueError(f"term '{term}' must consist of three letters 'g' or 'i'.")
        self._check_tomos(tomo1, tomo2, tomo3)

        f_K, dchi_dz, mask = self._distances(z)
        kernels = {"g": self.lensing_kernel, "i": self.ia_kernel}
        prefactor = dchi_dz/f_K**4
        for leg, tomo in zip(term, (tomo1, tomo2, tomo3)):
            prefactor = prefactor * kernels[leg](z,tomo)
        prefactor = jnp.where(mask, 0., prefactor)

        return prefactor[0] if scalar_input else prefactor

    #  Source clustering
    def prefactor_sc_001(self, z1, z2, tomo1, tomo2, tomo3):
        """
        Prefactor of the source-clustering term P(ell1/chi(z1), z1) P(ell2/chi(z2), z2), with the
        source clustering in bin tomo3. Contains both orderings, z2 > z1 and z1 > z2.
        """
        scalar_input = (jnp.ndim(z1) == 0) and (jnp.ndim(z2) == 0)
        z1 = jnp.atleast_1d(jnp.asarray(z1, dtype=float))
        z2 = jnp.atleast_1d(jnp.asarray(z2, dtype=float))
        assert z1.shape==z2.shape, "z-arrays must have same shape"

        self._check_tomos(tomo1, tomo2, tomo3)

        # Compute the required values
        dchi_dz1 = self.cosmo.dchi_dz(z1)
        dchi_dz2 = self.cosmo.dchi_dz(z2)

        pre2 = self.lensing_prefactor(z1, tomo1)
        pre3 = self.lensing_prefactor(z2, tomo2)

        # Evaluate comoving distance
        f_K_z1 = self.cosmo.comoving_distance(z1)
        f_K_z2 = self.cosmo.comoving_distance(z2)
        f_K_z1_safe = jnp.where(f_K_z1>0., f_K_z1, 1.)
        f_K_z2_safe = jnp.where(f_K_z2>0., f_K_z2, 1.)

        prefz2 = self.ps[tomo3](z2) * jnp.where((f_K_z2>0.) & (z2>z1), (1 - f_K_z1 / f_K_z2_safe), 0.)
        prefz2 *= self._pref_GG * (1 + z1)
        prefz1 = self.ps[tomo3](z1) * jnp.where((f_K_z1>0.) & (z1>z2), (1 - f_K_z2 / f_K_z1_safe), 0.)
        prefz1 *= self._pref_GG * (1 + z2)

        prefactor = pre2 * pre3 * (dchi_dz1 * prefz2 * jnp.where(f_K_z2>0., 1./f_K_z2_safe, 0.)
                                   + dchi_dz2 * prefz1 * jnp.where(f_K_z1>0., 1./f_K_z1_safe, 0.))

        return prefactor[0] if scalar_input else prefactor

