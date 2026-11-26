"""Tree-level EFT intrinsic-alignment bispectra on a (k1, k2, phi) grid. Bispectra in the b1g, c21g, c22g, c23g basis of arXiv:2504.10009,
in Limber (mu_i = 0, triangles in the plane of the sky).
Evaluated with JAX: P(k) once per call, the expressions jit-compiled.
"""
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)


def _angles(p1, p2, p3):
    eps = 1e-12
    mu12 = jnp.clip((p3**2 - p1**2 - p2**2) / (2 * p1 * p2), -1.0+eps, 1.0-eps)
    mu13 = jnp.clip((p2**2 - p1**2 - p3**2) / (2 * p1 * p3), -1.0+eps, 1.0-eps)
    mu23 = jnp.clip((p1**2 - p3**2 - p2**2) / (2 * p3 * p2), -1.0+eps, 1.0-eps)
    return mu12, mu13, mu23


def _bggi(p1, p2, p3, pk1, pk2, pk3, b1g, c21g, c22g, c23g):
    """One permutation, I leg on p3."""
    mu12, mu13, mu23 = _angles(p1, p2, p3)
    bispec = 2*(-0.5*(((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(((c23g*(1 - mu12**2))/2. + c21g*(-0.5*(mu12*(1 - mu12**2)*p2)/p1 + ((1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2)*pk1*pk2 + b1g*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.)*pk1*pk3 + b1g*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2)*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3))/p3**2 + (((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*((c22g*mu12**2 + (c23g*(1 + mu12**2))/2. + c21g*(-0.5*(mu12*(p1/p2 + (mu12**2*p2)/p1)) + ((p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2)*pk1*pk2 + b1g*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.)*pk1*pk3 + b1g*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2)*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3))/(2.*p3**2) + (2*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(((c22g*mu12*jnp.sqrt(1 - mu12**2))/2. + (c23g*mu12*jnp.sqrt(1 - mu12**2))/2. + c21g*(-0.5*(mu12**2*jnp.sqrt(1 - mu12**2)*p2)/p1 + (jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2)*pk1*pk2 + (b1g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.)*pk1*pk3)/p3**2 + (b1g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3)/p3**2))/p3**2)
    return bispec


def _bgii(p1, p2, p3, pk1, pk2, pk3, b1g, c21g, c22g, c23g):
    """One permutation, G leg on p1."""
    mu12, mu13, mu23 = _angles(p1, p2, p3)
    bispec = 2*((2*b1g*mu12**2*(1 - mu12**2) - (b1g*(0.6666666666666666 - mu12**2)*(-1 + 2*mu12**2))/2. + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*(-0.5*(((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*((c23g*(1 - mu12**2))/2. + c21g*(-0.5*(mu12*(1 - mu12**2)*p2)/p1 + ((1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (2*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*((c22g*mu12*jnp.sqrt(1 - mu12**2))/2. + (c23g*mu12*jnp.sqrt(1 - mu12**2))/2. + c21g*(-0.5*(mu12**2*jnp.sqrt(1 - mu12**2)*p2)/p1 + (jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(c22g*mu12**2 + (c23g*(1 + mu12**2))/2. + c21g*(-0.5*(mu12*(p1/p2 + (mu12**2*p2)/p1)) + ((p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/(2.*p3**2))*pk1*pk2 + ((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*(((-1 + 2*mu12**2)*((c23g*(1 + (p1 + mu12*p2)**2/p3**2))/2. - (c22g*mu13*(p1 + mu12*p2))/p3 + b1g*mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(mu13*(p1/p3 + (p1 + mu12*p2)**2/(p1*p3))) + mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2. + 2*mu12*jnp.sqrt(1 - mu12**2)*((c23g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2))/(2.*p3**2) - (c22g*jnp.sqrt(1 - mu12**2)*mu13*p2)/(2.*p3) + b1g*mu12*jnp.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(jnp.sqrt(1 - mu12**2)*mu13*p2*(p1 + mu12*p2))/(p1*p3) + mu12*jnp.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))) - ((-1 + 2*mu12**2)*((c23g*(1 - mu12**2)*p2**2)/(2.*p3**2) + b1g*(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*((1 - mu12**2)*mu13*p2**2)/(p1*p3) + (1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2.)*pk1*pk3 + (2*b1g*mu12**2*(1 - mu12**2) - (b1g*(0.6666666666666666 - mu12**2)*(-1 + 2*mu12**2))/2. + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3)
    return bispec


def _biii(p1, p2, p3, pk1, pk2, pk3, b1g, c21g, c22g, c23g):
    mu12, mu13, mu23 = _angles(p1, p2, p3)
    bispec = 2*((b1g*((b1g*(1 - 2*mu12**2)*(0.6666666666666666 - mu12**2))/2. + 2*b1g*mu12**2*(1 - mu12**2) + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*(-0.5*(((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*((c23g*(1 - mu12**2))/2. + c21g*(-0.5*(mu12*(1 - mu12**2)*p2)/p1 + ((1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (2*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*((c22g*mu12*jnp.sqrt(1 - mu12**2))/2. + (c23g*mu12*jnp.sqrt(1 - mu12**2))/2. + c21g*(-0.5*(mu12**2*jnp.sqrt(1 - mu12**2)*p2)/p1 + (jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(c22g*mu12**2 + (c23g*(1 + mu12**2))/2. + c21g*(-0.5*(mu12*(p1/p2 + (mu12**2*p2)/p1)) + ((p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/(2.*p3**2))*pk1*pk2)/2. + (b1g*((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*(((-1 + 2*mu12**2)*((c23g*(1 + (p1 + mu12*p2)**2/p3**2))/2. - (c22g*mu13*(p1 + mu12*p2))/p3 + b1g*mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(mu13*(p1/p3 + (p1 + mu12*p2)**2/(p1*p3))) + mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2. + 2*mu12*jnp.sqrt(1 - mu12**2)*((c23g*jnp.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2))/(2.*p3**2) - (c22g*jnp.sqrt(1 - mu12**2)*mu13*p2)/(2.*p3) + b1g*mu12*jnp.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(jnp.sqrt(1 - mu12**2)*mu13*p2*(p1 + mu12*p2))/(p1*p3) + mu12*jnp.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))) + ((1 - 2*mu12**2)*((c23g*(1 - mu12**2)*p2**2)/(2.*p3**2) + b1g*(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*((1 - mu12**2)*mu13*p2**2)/(p1*p3) + (1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2.)*pk1*pk3)/2. + ((b1g*(1 - 2*mu12**2)*(0.6666666666666666 - mu12**2))/2. + 2*b1g*mu12**2*(1 - mu12**2) + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*((-0.5*(c23g*(1 - mu12**2 + ((1 - mu12**2)*p2**2)/p3**2)) + (c21g*(1 - mu12**2)*mu23*p2)/p3 + (c22g*(1 - mu12**2)*mu23*p2)/p3)/2. + ((c23g*(mu12**2 + (p1 + mu12*p2)**2/p3**2))/2. - (c22g*mu12*mu23*(p1 + mu12*p2))/p3 + b1g*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.) + c21g*(0.7142857142857143 + (2*mu23**2)/7. - (mu23*((mu12**2*p2)/p3 + (p1 + mu12*p2)**2/(p2*p3)))/2. + (mu23*(p2/p3 + p3/p2))/2.))/2.)*pk2*pk3)
    return bispec


@jax.jit
def _ggi(k1, k2, k3, P1, P2, P3, c):
    """B_IGG + B_GIG + B_GGI."""
    return _bggi(k2, k3, k1, P2, P3, P1, *c) + _bggi(k1, k3, k2, P1, P3, P2, *c) + _bggi(k1, k2, k3, P1, P2, P3, *c)


@jax.jit
def _gii(k1, k2, k3, P1, P2, P3, c):
    """B_IIG + B_GII + B_IGI."""
    return _bgii(k3, k1, k2, P3, P1, P2, *c) + _bgii(k1, k2, k3, P1, P2, P3, *c) + _bgii(k2, k1, k3, P2, P1, P3, *c)


@jax.jit
def _iii(k1, k2, k3, P1, P2, P3, c):
    return _biii(k1, k2, k3, P1, P2, P3, *c)


class eft_ia_bispectra:
    """GGI, GII and III bispectra of the EFT of IA at tree level, each summed over its permutations.

    G is a matter (lensing) leg, I an intrinsic-alignment leg. For input k [h/Mpc] and phi the outputs
    have shape (len(k), len(k), len(phi)), indexed [k1, k2, phi], with
    k3 = sqrt(k1^2 + k2^2 + 2 k1 k2 cos(phi)) as in apertureStatistics_z_dependent. Units (Mpc/h)^6, JAX arrays.

    Args:
        cosmo: object with pk_lin(k, z) and pk_nl(k, z) in h units, e.g. cosmo.cosmology_cloelib.
            Its k range has to cover k3, i.e. up to 2 max(k).
        bk, bkk, bdk, bt: EFT IA bias parameters b_K, b_KK, b_dK, b_t of the shape field
            g_ij = b_K K_ij + ..., with gamma_E = (g_xx - g_yy) / 2 in the frame of k. The pure-b_K parts
            are (b_K / 2)^n B_mm for n IA legs, so b_K ~ 2 A_IA (NLA limit).
        NL: use the non-linear instead of the linear matter P(k).
    """

    def __init__(self, cosmo, bk=0, bkk=0, bdk=0, bt=0, NL=False):
        self.cosmo = cosmo
        self.bk, self.bkk, self.bdk, self.bt = bk, bkk, bdk, bt
        self.NL = NL

    def ggi(self, k, phi, z):
        """B_IGG + B_GIG + B_GGI."""
        return _ggi(*self._grid(k, phi, z), self._coefficients())

    def gii(self, k, phi, z):
        """B_IIG + B_GII + B_IGI."""
        return _gii(*self._grid(k, phi, z), self._coefficients())

    def iii(self, k, phi, z):
        """B_III."""
        return _iii(*self._grid(k, phi, z), self._coefficients())

    def triangles(self, term, k1, k2, k3, z):
        """B for arbitrary triangles: term 'ggi', 'gii' or 'iii' (summed over permutations), k1, k2, k3 [h/Mpc]
        of one shape. Inputs are padded to a power-of-two length, so that jit compiles only a few shapes."""
        f = {'ggi': _ggi, 'gii': _gii, 'iii': _iii}[term]
        pk = self.cosmo.pk_nl if self.NL else self.cosmo.pk_lin
        shape = jnp.shape(k1)
        k = [jnp.ravel(jnp.asarray(q, dtype=float)) for q in (k1, k2, k3)]
        n = k[0].size
        pad = (1 << max(n - 1, 0).bit_length()) - n
        args = [jnp.pad(q, (0, pad), mode='edge') for q in k + [pk(q, z) for q in k]]
        return f(*args, self._coefficients())[:n].reshape(shape)

    def _grid(self, k, phi, z):
        """k1, k2, k3 on the grid and P(k): P(k1), P(k2) from the 1D k (broadcast), P(k3) on the grid."""
        k = jnp.asarray(k, dtype=float)
        k1, k2, ph = jnp.meshgrid(k, k, jnp.asarray(phi, dtype=float), indexing='ij')
        k3 = jnp.sqrt(k1**2 + k2**2 + 2 * k1 * k2 * jnp.cos(ph))
        pk = self.cosmo.pk_nl if self.NL else self.cosmo.pk_lin
        Pk = pk(k, z)
        return k1, k2, k3, Pk[:, None, None], Pk[None, :, None], pk(k3, z)

    def _coefficients(self):
        """b1g, c21g, c22g, c23g from b_K, b_KK, b_dK, b_t."""
        b1g = self.bk
        b21 = self.bdk + 1/3*self.bkk
        b22 = self.bdk - 2/3*self.bkk - 8/7 * self.bt
        b23 = self.bdk - 2/3*self.bkk
        c21g = 7/20*(b22 - b23)
        c22g = b21 - 7/20*b22 - 13/20*b23
        c23g = b23
        return b1g, c21g, c22g, c23g
