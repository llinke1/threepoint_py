import numpy as np
from cubature import cubature
import vegas

from .apertureStatistics import uHat


class apertureStatistics_z_dependent:

    def __init__(self, cosmo, ell_min=1, ell_max=20000, integration_method='cubature_eta') -> None:
        self.cosmo = cosmo
        self.ell_min = ell_min
        self.ell_max = ell_max
        self.integration_method = integration_method

    def _get_bispectrum(self, mode, k1, k2, k3, z, pk_interp):
        c = self.cosmo
        if mode == "GGG":
            return c.bispec(k1, k2, k3, z)
        dispatch = {
            "IGG": lambda: c.bispectrum_bigg(k1, k2, k3, pk_interp),
            "GIG": lambda: c.bispectrum_bigg(k2, k1, k3, pk_interp),
            "GGI": lambda: c.bispectrum_bigg(k3, k1, k2, pk_interp),
            "IIG": lambda: c.bispectrum_bgii(k3, k1, k2, pk_interp),
            "GII": lambda: c.bispectrum_bgii(k1, k2, k3, pk_interp),
            "IGI": lambda: c.bispectrum_bgii(k2, k1, k3, pk_interp),
            "III": lambda: c.bispectrum_biii(k1, k2, k3, pk_interp),
        }
        if mode not in dispatch:
            raise ValueError(f"Unknown mode: {mode!r}")
        return dispatch[mode]()

    def Map3(self, theta1, theta2, theta3, z, mode='GGG', NL=False, eta_cut=20):
        chi = self.cosmo.fk(z)
        pk_interp = self.cosmo.get_pk_interp(z, NL) if mode != 'GGG' else None

        def integrand(x):
            ell1, ell2, phi = x
            return self.integrand_Map3(ell1, ell2, phi, theta1, theta2,
                                       theta3, z, chi, mode, pk_interp)

        prefactor = 1.0 / (8.0 * np.pi**3)

        if self.integration_method == 'cubature':
            result, _ = cubature(
                integrand, ndim=3, fdim=1,
                xmin=np.array([self.ell_min, self.ell_min, 0]),
                xmax=np.array([self.ell_max, self.ell_max, np.pi]),  # E modes only; B modes have a sign flip
                maxEval=100000
            )
            return 2 * result[0] * prefactor

        elif self.integration_method == 'vegas':
            # only here for validation and testing
            integ = vegas.Integrator([
                [self.ell_min, self.ell_max],
                [self.ell_min, self.ell_max],
                [0.0, np.pi],
            ])
            integ(integrand, nitn=10, neval=5000)
            result = integ(integrand, nitn=50, neval=15000)
            return 2 * result.mean * prefactor

        elif self.integration_method == 'cubature_eta':
            eta1_min = self.ell_min * theta1
            eta2_min = self.ell_min * theta2
            eta1_max = min(self.ell_max * theta1, eta_cut)
            eta2_max = min(self.ell_max * theta2, eta_cut)

            if pk_interp is not None:
                c = self.cosmo
                _get_B = {
                    "IGG": lambda k1, k2, k3: c.bispectrum_bigg(k1, k2, k3, pk_interp),
                    "GIG": lambda k1, k2, k3: c.bispectrum_bigg(k2, k1, k3, pk_interp),
                    "GGI": lambda k1, k2, k3: c.bispectrum_bigg(k3, k1, k2, pk_interp),
                    "IIG": lambda k1, k2, k3: c.bispectrum_bgii(k3, k1, k2, pk_interp),
                    "GII": lambda k1, k2, k3: c.bispectrum_bgii(k1, k2, k3, pk_interp),
                    "IGI": lambda k1, k2, k3: c.bispectrum_bgii(k2, k1, k3, pk_interp),
                    "III": lambda k1, k2, k3: c.bispectrum_biii(k1, k2, k3, pk_interp),
                }[mode]

                def integrand_eta(x):
                    ell1 = x[:, 0] / theta1
                    ell2 = x[:, 1] / theta2
                    phi  = x[:, 2]
                    ell3 = np.sqrt(ell1**2 + ell2**2 + 2.0 * ell1 * ell2 * np.cos(phi))
                    B = _get_B(ell1 / chi, ell2 / chi, ell3 / chi)
                    return (ell1 * ell2 / (theta1 * theta2)) * B \
                           * uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)

                result, _ = cubature(
                    integrand_eta, ndim=3, fdim=1,
                    xmin=np.array([eta1_min, eta2_min, 0.0]),
                    xmax=np.array([eta1_max, eta2_max, np.pi]),
                    maxEval=100000, vectorized=True
                )
            else:
                def integrand_eta(x):
                    eta1, eta2, phi = x
                    return (1.0 / (theta1 * theta2)) * self.integrand_Map3(
                        eta1 / theta1, eta2 / theta2, phi,
                        theta1, theta2, theta3, z, chi, mode, pk_interp
                    )

                result, _ = cubature(
                    integrand_eta, ndim=3, fdim=1,
                    xmin=np.array([eta1_min, eta2_min, 0.0]),
                    xmax=np.array([eta1_max, eta2_max, np.pi]),
                    maxEval=100000
                )

            return 2.0 * result[0] * prefactor

        elif self.integration_method == 'cubature_eta_relabel':
            # Same as 'cubature_eta', but the leg with the smallest aperture is derived from the other
            # two (ell_c = |ell_a + ell_b|) instead of always ell3. If the derived leg has the largest
            # aperture, the integrand only lives on a thin ridge around phi = pi that the cubature never
            # samples (Map3 wrong by up to 100% for theta3 / max(theta1, theta2) >~ 16). Which two legs
            # are integrated over is a free choice (Jacobian 1), and the bispectrum is still called with
            # (k1, k2, k3) in their original order, so no symmetry of the bispectrum is assumed.
            thetas = (theta1, theta2, theta3)
            ic = 2 - int(np.argmin(thetas[::-1]))  # derived leg: smallest aperture, on ties the last leg
            ia, ib = [i for i in range(3) if i != ic]
            ta, tb = thetas[ia], thetas[ib]

            def integrand_eta(x):
                eta_a, eta_b, phi = x.T
                ells = [None, None, None]
                ells[ia] = eta_a / ta
                ells[ib] = eta_b / tb
                ells[ic] = np.sqrt(ells[ia]**2 + ells[ib]**2 + 2.0 * ells[ia] * ells[ib] * np.cos(phi))
                ell1, ell2, ell3 = ells
                B = self._get_bispectrum(mode, ell1 / chi, ell2 / chi, ell3 / chi, z, pk_interp)
                return (ells[ia] * ells[ib] / (ta * tb)) * B \
                       * uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)

            result, _ = cubature(
                integrand_eta, ndim=3, fdim=1,
                xmin=np.array([self.ell_min * ta, self.ell_min * tb, 0.0]),
                xmax=np.array([min(self.ell_max * ta, eta_cut), min(self.ell_max * tb, eta_cut), np.pi]),
                maxEval=100000,
                vectorized=pk_interp is not None  # cosmo.bispec cannot take k arrays at a single z
            )

            return 2.0 * result[0] * prefactor

        else:
            raise ValueError(f"Unknown integration_method: {self.integration_method!r}")

    def integrand_Map3(self, ell1, ell2, phi, theta1, theta2, theta3,
                       z, chi, mode='GGG', pk_interp=None):
        ell3 = np.sqrt(ell1**2 + ell2**2 + 2.0 * ell1 * ell2 * np.cos(phi))
        k1, k2, k3 = ell1 / chi, ell2 / chi, ell3 / chi
        B = self._get_bispectrum(mode, k1, k2, k3, z, pk_interp)
        return (
            ell1 * ell2 * B
            * uHat(ell1 * theta1)
            * uHat(ell2 * theta2)
            * uHat(ell3 * theta3)
        )
