"""Tree-level EFT intrinsic-alignment bispectra on a (k1, k2, phi) grid.

Expressions copied from threepoint_py branch eft (cosmology_numba.bispectrum_bggi/bgii/biii): basis
transformation as in Bakx+ 2023, bispectra in the b1g, c21g, c22g, c23g basis of arXiv:2504.10009,
in Limber (mu_i = 0, triangles in the plane of the sky).
"""
import numpy as np


class eft_ia_bispectra:
    """GGI, GII and III bispectra of the EFT of IA at tree level, each summed over its permutations.

    G is a matter (lensing) leg, I an intrinsic-alignment leg. For input k [h/Mpc] and phi the outputs
    have shape (len(k), len(k), len(phi)), indexed [k1, k2, phi], with
    k3 = sqrt(k1^2 + k2^2 + 2 k1 k2 cos(phi)) as in apertureStatistics_z_dependent. Units (Mpc/h)^6.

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
        """B_IGG + B_GIG + B_GGI; _bggi(p1, p2, p3) has the I leg on p3."""
        k1, k2, k3, pk = self._grid(k, phi, z)
        return self._bggi(k2, k3, k1, pk) + self._bggi(k1, k3, k2, pk) + self._bggi(k1, k2, k3, pk)

    def gii(self, k, phi, z):
        """B_IIG + B_GII + B_IGI; _bgii(p1, p2, p3) has the G leg on p1."""
        k1, k2, k3, pk = self._grid(k, phi, z)
        return self._bgii(k3, k1, k2, pk) + self._bgii(k1, k2, k3, pk) + self._bgii(k2, k1, k3, pk)

    def iii(self, k, phi, z):
        """B_III."""
        k1, k2, k3, pk = self._grid(k, phi, z)
        return self._biii(k1, k2, k3, pk)

    def _grid(self, k, phi, z):
        k1, k2, phi = np.meshgrid(np.asarray(k, dtype=float), np.asarray(k, dtype=float),
                                  np.asarray(phi, dtype=float), indexing='ij')
        k3 = np.sqrt(k1**2 + k2**2 + 2 * k1 * k2 * np.cos(phi))
        pk_of_kz = self.cosmo.pk_nl if self.NL else self.cosmo.pk_lin
        return k1, k2, k3, lambda q: pk_of_kz(q, z)

    def _eft_setup(self, p1, p2, p3, pk_interp):
        pk1 = pk_interp(p1)
        pk2 = pk_interp(p2)
        pk3 = pk_interp(p3)
        eps = 1e-12
        mu12 = np.clip((p3**2 - p1**2 - p2**2) / (2 * p1 * p2), -1.0+eps, 1.0-eps)
        mu13 = np.clip((p2**2 - p1**2 - p3**2) / (2 * p1 * p3), -1.0+eps, 1.0-eps)
        mu23 = np.clip((p1**2 - p3**2 - p2**2) / (2 * p3 * p2), -1.0+eps, 1.0-eps)
        b1g = self.bk
        b21 = self.bdk + 1/3*self.bkk
        b22 = self.bdk - 2/3*self.bkk - 8/7 * self.bt
        b23 = self.bdk - 2/3*self.bkk
        c21g = 7/20*(b22 - b23)
        c22g = b21 - 7/20*b22 - 13/20*b23
        c23g = b23
        return pk1, pk2, pk3, mu12, mu13, mu23, b1g, c21g, c22g, c23g

    def _bggi(self, p1, p2, p3, pk_interp):
        pk1, pk2, pk3, mu12, mu13, mu23, b1g, c21g, c22g, c23g = self._eft_setup(p1, p2, p3, pk_interp)
        bispec = 2*(-0.5*(((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(((c23g*(1 - mu12**2))/2. + c21g*(-0.5*(mu12*(1 - mu12**2)*p2)/p1 + ((1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2)*pk1*pk2 + b1g*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.)*pk1*pk3 + b1g*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2)*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3))/p3**2 + (((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*((c22g*mu12**2 + (c23g*(1 + mu12**2))/2. + c21g*(-0.5*(mu12*(p1/p2 + (mu12**2*p2)/p1)) + ((p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2)*pk1*pk2 + b1g*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.)*pk1*pk3 + b1g*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2)*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3))/(2.*p3**2) + (2*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(((c22g*mu12*np.sqrt(1 - mu12**2))/2. + (c23g*mu12*np.sqrt(1 - mu12**2))/2. + c21g*(-0.5*(mu12**2*np.sqrt(1 - mu12**2)*p2)/p1 + (np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2)*pk1*pk2 + (b1g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.)*pk1*pk3)/p3**2 + (b1g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3)/p3**2))/p3**2)
        return bispec

    def _bgii(self, p1, p2, p3, pk_interp):
        pk1, pk2, pk3, mu12, mu13, mu23, b1g, c21g, c22g, c23g = self._eft_setup(p1, p2, p3, pk_interp)
        bispec = 2*((2*b1g*mu12**2*(1 - mu12**2) - (b1g*(0.6666666666666666 - mu12**2)*(-1 + 2*mu12**2))/2. + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*(-0.5*(((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*((c23g*(1 - mu12**2))/2. + c21g*(-0.5*(mu12*(1 - mu12**2)*p2)/p1 + ((1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (2*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*((c22g*mu12*np.sqrt(1 - mu12**2))/2. + (c23g*mu12*np.sqrt(1 - mu12**2))/2. + c21g*(-0.5*(mu12**2*np.sqrt(1 - mu12**2)*p2)/p1 + (np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(c22g*mu12**2 + (c23g*(1 + mu12**2))/2. + c21g*(-0.5*(mu12*(p1/p2 + (mu12**2*p2)/p1)) + ((p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/(2.*p3**2))*pk1*pk2 + ((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*(((-1 + 2*mu12**2)*((c23g*(1 + (p1 + mu12*p2)**2/p3**2))/2. - (c22g*mu13*(p1 + mu12*p2))/p3 + b1g*mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(mu13*(p1/p3 + (p1 + mu12*p2)**2/(p1*p3))) + mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2. + 2*mu12*np.sqrt(1 - mu12**2)*((c23g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2))/(2.*p3**2) - (c22g*np.sqrt(1 - mu12**2)*mu13*p2)/(2.*p3) + b1g*mu12*np.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(np.sqrt(1 - mu12**2)*mu13*p2*(p1 + mu12*p2))/(p1*p3) + mu12*np.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))) - ((-1 + 2*mu12**2)*((c23g*(1 - mu12**2)*p2**2)/(2.*p3**2) + b1g*(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*((1 - mu12**2)*mu13*p2**2)/(p1*p3) + (1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2.)*pk1*pk3 + (2*b1g*mu12**2*(1 - mu12**2) - (b1g*(0.6666666666666666 - mu12**2)*(-1 + 2*mu12**2))/2. + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.)*pk2*pk3)
        return bispec

    def _biii(self, p1, p2, p3, pk_interp):
        pk1, pk2, pk3, mu12, mu13, mu23, b1g, c21g, c22g, c23g = self._eft_setup(p1, p2, p3, pk_interp)
        bispec = 2*((b1g*((b1g*(1 - 2*mu12**2)*(0.6666666666666666 - mu12**2))/2. + 2*b1g*mu12**2*(1 - mu12**2) + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*(-0.5*(((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*((c23g*(1 - mu12**2))/2. + c21g*(-0.5*(mu12*(1 - mu12**2)*p2)/p1 + ((1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(1 - mu12**2)*p2**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (2*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*((c22g*mu12*np.sqrt(1 - mu12**2))/2. + (c23g*mu12*np.sqrt(1 - mu12**2))/2. + c21g*(-0.5*(mu12**2*np.sqrt(1 - mu12**2)*p2)/p1 + (np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2)*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/p3**2 + (((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(c22g*mu12**2 + (c23g*(1 + mu12**2))/2. + c21g*(-0.5*(mu12*(p1/p2 + (mu12**2*p2)/p1)) + ((p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2) + (b1g*(p1 + mu12*p2)**2*(0.7142857142857143 + (2*mu12**2)/7. + (mu12*(p1/p2 + p2/p1))/2.))/p3**2))/(2.*p3**2))*pk1*pk2)/2. + (b1g*((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*(((-1 + 2*mu12**2)*((c23g*(1 + (p1 + mu12*p2)**2/p3**2))/2. - (c22g*mu13*(p1 + mu12*p2))/p3 + b1g*mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(mu13*(p1/p3 + (p1 + mu12*p2)**2/(p1*p3))) + mu12**2*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2. + 2*mu12*np.sqrt(1 - mu12**2)*((c23g*np.sqrt(1 - mu12**2)*p2*(p1 + mu12*p2))/(2.*p3**2) - (c22g*np.sqrt(1 - mu12**2)*mu13*p2)/(2.*p3) + b1g*mu12*np.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*(np.sqrt(1 - mu12**2)*mu13*p2*(p1 + mu12*p2))/(p1*p3) + mu12*np.sqrt(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))) + ((1 - 2*mu12**2)*((c23g*(1 - mu12**2)*p2**2)/(2.*p3**2) + b1g*(1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.) + c21g*(-0.5*((1 - mu12**2)*mu13*p2**2)/(p1*p3) + (1 - mu12**2)*(0.7142857142857143 + (2*mu13**2)/7. + (mu13*(p1/p3 + p3/p1))/2.))))/2.)*pk1*pk3)/2. + ((b1g*(1 - 2*mu12**2)*(0.6666666666666666 - mu12**2))/2. + 2*b1g*mu12**2*(1 - mu12**2) + (b1g*(-0.3333333333333333 + mu12**2)*(-1 + 2*mu12**2))/2.)*((2*b1g*(1 - mu12**2)*p2**2*(p1 + mu12*p2)**2)/p3**4 - (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + ((1 - mu12**2)*p2**2)/p3**2))/(2.*p3**2) + (b1g*((-1 + mu12**2)*p2**2 + (p1 + mu12*p2)**2)*(-0.3333333333333333 + (p1 + mu12*p2)**2/p3**2))/(2.*p3**2))*((-0.5*(c23g*(1 - mu12**2 + ((1 - mu12**2)*p2**2)/p3**2)) + (c21g*(1 - mu12**2)*mu23*p2)/p3 + (c22g*(1 - mu12**2)*mu23*p2)/p3)/2. + ((c23g*(mu12**2 + (p1 + mu12*p2)**2/p3**2))/2. - (c22g*mu12*mu23*(p1 + mu12*p2))/p3 + b1g*(0.7142857142857143 + (2*mu23**2)/7. + (mu23*(p2/p3 + p3/p2))/2.) + c21g*(0.7142857142857143 + (2*mu23**2)/7. - (mu23*((mu12**2*p2)/p3 + (p1 + mu12*p2)**2/(p2*p3)))/2. + (mu23*(p2/p3 + p3/p2))/2.))/2.)*pk2*pk3)
        return bispec
