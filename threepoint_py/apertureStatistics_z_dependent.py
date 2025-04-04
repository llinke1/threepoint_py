import numpy as np
from cubature import cubature

from .apertureStatistics import uHat

class apertureStatistics_z_dependent:

    def __init__(self, cosmo, ell_min=1, ell_max=20000) -> None:
        self.cosmo = cosmo
        self.ell_min = ell_min
        self.ell_max = ell_max

    def Map3(self, theta1, theta2, theta3, z):
        chi = self.cosmo.fk(z)  # Precompute chi

        def integrand(x):
            ell1, ell2, phi = x
            return self.integrand_Map3(ell1, ell2, phi, theta1, theta2, theta3, z, chi)

        # Compute integral using sparse-grid quadrature
        result, error = cubature(
            integrand, ndim=3, fdim=1,
            xmin=np.array([self.ell_min, self.ell_min, 0]),
            xmax=np.array([self.ell_max, self.ell_max, np.pi]),
            maxEval=100000
        )

        # Prefactor
        prefactor = 1. / 8 / np.pi**3
        return 2 * result[0] * prefactor

    def integrand_Map3(self, ell1, ell2, phi, theta1, theta2, theta3, z, chi):
        ell3 = np.sqrt(ell1**2 + ell2**2 + 2 * ell1 * ell2 * np.cos(phi))
        B = self.cosmo.bispec(ell1/chi, ell2/chi, ell3/chi, z)
        return ell1 * ell2 * B * uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)