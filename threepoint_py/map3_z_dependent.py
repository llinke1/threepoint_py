import numpy as np
import jax
import jax.numpy as jnp
import interpax
from .limber import limber

jax.config.update("jax_enable_x64", True)

def uHat(eta):
    tmp = 0.5 * eta**2
    return tmp * jnp.exp(-tmp)

@jax.jit
def _sum_bispectrum(bispec, filters):
    return jnp.tensordot(bispec, filters, axes=3)

@jax.jit
def _phi_summed_filter(ell1_grid, ell2_grid, ell3_grid, theta_triplet):
    filters = uHat(ell1_grid * theta_triplet[0]) * uHat(ell2_grid * theta_triplet[1]) * uHat(ell3_grid * theta_triplet[2])
    return jnp.sum(filters * (ell1_grid * ell2_grid)**2, axis=2)

def trapezoid(y, x, axis=-1):
    y = jnp.moveaxis(y, axis, -1)
    return jnp.sum(0.5*(y[..., 1:]+y[..., :-1])*jnp.diff(x), axis=-1)


class apertureStatistics_z_dependent:

    def __init__(self, cosmo, ell_min=1, ell_max=20000):
        self.cosmo = cosmo
        self.ell_min = ell_min
        self.ell_max = ell_max

    def map3_z(self, thetas, z, bispecs=[], method="sum", **kwargs):
        """
        * thetas in rad, shape (n_combinations, 3)
        * list of callable bispec methods, each with args (k, phi, z)
        * method=="sum": kwargs has keys 'dlogell' (float), 'nphi' (int)
        Returns result of shape (n_combinations, n_z).
        """
        z = np.atleast_1d(z)
        if method=="sum":
            return self.map3_z_Riemann_sum(thetas, z, bispecs, kernel="bispectrum", **kwargs)
        else:
            raise ValueError(method+" not available.")

    def map3_z1z2(self, thetas, z1, z2=None, method="sum", **kwargs):
        """
        * thetas in rad, shape (n_combinations, 3)
        * method=="sum": kwargs has keys 'dlogell' (float), 'nphi' (int)
        Returns result of shape (3, n_combinations, n_z1, n_z2).
        """
        z1 = np.atleast_1d(z1)
        if method=="sum":
            return self.map3_z_Riemann_sum(thetas, z1, kernel="powerspectra_sc", z2=z2, **kwargs)
        else:
            raise ValueError(method+" not available.")

    def map3_z_Riemann_sum(self, thetas, z, bispecs=[], kernel="bispectrum", z2=None, 
                           dlogell=0.15, nphi=64, ell_range_from_filter=True, verbose=True):
        """
        kernel == "bispectrum": bispectrum evaluated for every z. Returns (n_combinations, n_z).

        kernel == "powerspectra_sc": product of two power spectra at two redshifts (source clustering, IA),
            for the theta leg pairs (a, b) = (1, 2), (1, 3), (2, 3). Returns (3, n_combinations, n_z, n_z2).
        """
        thetas = jnp.atleast_2d(thetas)
        z = np.atleast_1d(z)
        f_K = self.cosmo.comoving_distance(z)

        if ell_range_from_filter:
            lmin = max(self.ell_min, 1e-3 / thetas.max())
            lmax = min(self.ell_max, 12.0 / thetas.min())
        else:
            lmin, lmax = self.ell_min, self.ell_max

        n_ell = int(np.ceil(np.log(lmax / lmin) / dlogell))
        dlnl = np.log(lmax / lmin) / n_ell
        ell = lmin * np.exp((np.arange(n_ell) + 0.5) * dlnl)
        dphi = np.pi/nphi
        phi = (np.arange(nphi) + 0.5) * dphi
        ell1_grid, ell2_grid, phi_grid = np.meshgrid(ell, ell, phi, indexing="ij")
        ell3_grid = np.sqrt(ell1_grid**2 + ell2_grid**2 + 2*ell1_grid*ell2_grid*np.cos(phi_grid))
        if verbose:
            print(f"Use ellim={lmin}, ellmax={lmax}, dlnl={dlnl} -> 3D ell1-ell2-phi-grid has {np.prod(ell1_grid.shape)} elements each.")
        norm = dlnl*dlnl*dphi*2/(8*np.pi**3)

        if kernel == "bispectrum":
            filters = uHat(jnp.asarray(ell1_grid)[...,None]*thetas[:,0]) \
                    * uHat(jnp.asarray(ell2_grid)[...,None]*thetas[:,1]) \
                    * uHat(jnp.asarray(ell3_grid)[...,None]*thetas[:,2])
            filters *= jnp.asarray((ell1_grid*ell2_grid)**2)[...,None]

            result = []
            for _bfunc in bispecs:
                _res = []
                for _z,_f_K in zip(z,f_K):
                    b = _bfunc(ell/_f_K, phi, _z)
                    _res.append(_sum_bispectrum(jnp.asarray(b), filters))
                result.append(jnp.stack(_res, axis=1)*norm)
            return result

        elif kernel == "powerspectra_sc":
            z2 = z if z2 is None else np.atleast_1d(z2)
            thetas_pairs = jnp.asarray(np.concatenate([thetas[:, [0, 1, 2]], thetas[:, [0, 2, 1]], thetas[:, [1, 2, 0]]]))
            ell1_grid, ell2_grid, ell3_grid = jnp.asarray(ell1_grid), jnp.asarray(ell2_grid), jnp.asarray(ell3_grid)
            filters = jax.lax.map(lambda theta_triplet: _phi_summed_filter(ell1_grid, ell2_grid, ell3_grid, theta_triplet),
                                  thetas_pairs) # (3*n_thetas, n_ell, n_ell)

            f_K2 = self.cosmo.comoving_distance(z2)
            pk_z1 = self.cosmo.pk_nl(ell[None,:]/f_K[:,None], z[:,None]) # (n_z, n_ell)
            pk_z2 = self.cosmo.pk_nl(ell[None,:]/f_K2[:,None], z2[:,None]) # (n_z2, n_ell)

            result = jnp.einsum("ai,cij,bj->cab", pk_z1, filters, pk_z2)*norm
            return result.reshape(3, thetas.shape[0], z.size, z2.size)

        else:
            raise ValueError(f"kernel '{kernel}' not available. Use 'bispectrum' or 'powerspectra_sc'.")

    #  Limber projections
    def limber_map3_z(self, z, nzs, map3_z=[], kernels=[], interpolation=None, n_z_fine=2000,
                      z_fine=None, z_weights=None, lim=None):
        """
        Limber integral for Map3_z-grid.

        map3_z : list of map3_z arrays with shapes (n_combinations, n_z)
        z : (n_z,) increasing redshifts of map3_z
        nzs : list of [zlow, zhigh, nz] per bin (ignored if lim is given)
        kernels : list of 'ggg' and/or the ia terms, must match length of map3_z
        interpolation : None, or a valid method for interpax.interp1d, e.g. "cubic". 
            For a simulation, z_fine = the lens planes' redshifts (and build lim with zinterp=z_fine).
        z_weights : optional integration weights on the integration grid (z or z_fine), e.g. the shell widths of a simulation.
        lim : limber object 

        Returns result of shape (n_tomo_combinations, n_combinations) and the tomo. combinations (z1, z2, z3).
        """
        assert len(map3_z) == len(kernels), "one kernel per map3_z array"
        
        z = jnp.atleast_1d(jnp.asarray(z, dtype=float))
        map3_z = jnp.asarray(map3_z)
        if interpolation is None:
            z_integration = z
            map3_integration = map3_z
        else:
            z_integration = jnp.union1d(jnp.linspace(z[0], z[-1], n_z_fine), z) if z_fine is None else jnp.asarray(z_fine, dtype=float)
            map3_integration = [interpax.interp1d(z_integration, z, x, method=interpolation, extrap=0., axis=-1) for x in map3_z]

        if lim is None:
            lim = limber(self.cosmo, nzs)
        nbinsz = lim.Ntomo
        tomos = [(z1, z2, z3) for z1 in range(nbinsz) for z2 in range(z1, nbinsz) for z3 in range(z2, nbinsz)]

        integrand = jnp.zeros((len(tomos), *map3_integration[0].shape))
        for x,term in zip(map3_integration, kernels):
            pref = jnp.stack([lim.prefactor_bispectrum(z_integration, term, *tomo) for tomo in tomos])
            integrand = integrand + pref[:,None,:]*x[None,:,:] # (n_tomo, n_theta, n_z)

        if z_weights is None:
            result = trapezoid(integrand, jnp.asarray(z_integration))
        else:
            result = jnp.sum(integrand * jnp.asarray(z_weights), axis=-1)
        return result, tomos

    def limber_map3_z1z2(self, map3_z1z2, z, nzs, bias, interpolation=None, n_z_fine=400, z_fine=None,
                         z_weights=None, lim=None):
        """
        Compute Limber-integral of source-clustering contribution.

        map3_z1z2 : (3, n_combinations, n_z, n_z), from map3_z1z2 (or an emulator), on the same z grid for z1 and z2
        bias : linear galaxy bias, scalar or one value per tomographic bin
        interpolation : None, or a valid method for interpax.interp1d, e.g."cubic"
        z_weights : optional integration weights on the 1D integration grid (applied along z1 and z2)

        Returns jax array (n_tomo_combinations, n_combinations) and the tomo. combinations (z1, z2, z3).
        """
        z = np.atleast_1d(np.asarray(z, dtype=float))
        map3_z1z2 = jnp.asarray(map3_z1z2)
        if interpolation is None:
            z_integration = z
            map3_integration = map3_z1z2
        else:
            z_integration = np.linspace(z[0], z[-1], n_z_fine) if z_fine is None else np.asarray(z_fine, dtype=float)
            map3_integration = interpax.interp1d(z_integration, z, map3_z1z2, method=interpolation, extrap=0., axis=-1)
            map3_integration = interpax.interp1d(z_integration, z, map3_integration, method=interpolation, extrap=0., axis=-2)

        if lim is None:
            lim = limber(self.cosmo, nzs)
        bias = jnp.broadcast_to(jnp.asarray(bias, dtype=float), (lim.Ntomo,))
        z1_mesh, z2_mesh = np.meshgrid(z_integration, z_integration, indexing="ij")

        nbinsz = lim.Ntomo
        tomos = [(z1, z2, z3) for z1 in range(nbinsz) for z2 in range(z1, nbinsz) for z3 in range(z2, nbinsz)]
        result = []
        for tomo1, tomo2, tomo3 in tomos:
            pref = jnp.stack([bias[tomo3] * lim.prefactor_sc_001(z1_mesh, z2_mesh, tomo1, tomo2, tomo3),
                              bias[tomo2] * lim.prefactor_sc_001(z1_mesh, z2_mesh, tomo1, tomo3, tomo2),
                              bias[tomo1] * lim.prefactor_sc_001(z1_mesh, z2_mesh, tomo2, tomo3, tomo1)])
            integrand = jnp.einsum("pab,pcab->cab", pref, map3_integration)
            if z_weights is None:
                integral = trapezoid(trapezoid(integrand, jnp.asarray(z_integration)), jnp.asarray(z_integration))
            else:
                weights = jnp.asarray(z_weights)
                integral = jnp.einsum("cab,a,b->c", integrand, weights, weights)
            result.append(integral)
        return jnp.stack(result), tomos

