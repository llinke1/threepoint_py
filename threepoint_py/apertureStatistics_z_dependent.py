import numpy as np
from cubature import cubature

from .apertureStatistics import uHat

class apertureStatistics_z_dependent:

    def __init__(self, cosmo, ell_min=1, ell_max=20000) -> None:
        self.cosmo = cosmo
        self.ell_min = ell_min
        self.ell_max = ell_max

    def Map3_old(self, theta1, theta2, theta3, z):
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
    

    def Map3_fixedgrid(self, theta1, theta2, theta3, z, N_ell=40, N_phi=30):
        chi = self.cosmo.fk(z)

        ell1 = np.linspace(self.ell_min, self.ell_max, N_ell)
        ell2 = np.linspace(self.ell_min, self.ell_max, N_ell)
        phi  = np.linspace(0, np.pi, N_phi, endpoint=False)

        d_ell1 = ell1[1] - ell1[0]
        d_ell2 = ell2[1] - ell2[0]
        d_phi  = phi[1] - phi[0]

        result = 0.0
        for l1 in ell1:
            for l2 in ell2:
                for ph in phi:
                    l3 = np.sqrt(l1**2 + l2**2 + 2 * l1 * l2 * np.cos(ph))
                    B = self.cosmo.bispec(l1/chi, l2/chi, l3/chi, z)
                    integrand = l1 * l2 * B * uHat(l1 * theta1) * uHat(l2 * theta2) * uHat(l3 * theta3)
                    result += integrand

        volume = d_ell1 * d_ell2 * d_phi
        prefactor = 2 / (8 * np.pi**3)
        return result * volume * prefactor
    


    def Map3(self, theta1, theta2, theta3, z,
                            N_ell=40, N_phi=60, ell_min=None, ell_max=None):
        """
        Compute ⟨Map³⟩ using fixed-grid quadrature over log(ell1), log(ell2), and phi,
        with full vectorization of bispectrum evaluation.
        """
        ell_min = ell_min or self.ell_min
        ell_max = ell_max or self.ell_max
        chi = self.cosmo.fk(z)

        # Create log-ell and phi grids
        log_ell1 = np.linspace(np.log(ell_min), np.log(ell_max), N_ell)
        log_ell2 = np.linspace(np.log(ell_min), np.log(ell_max), N_ell)
        phi_vals = np.linspace(0, np.pi, N_phi, endpoint=False)

        ell1 = np.exp(log_ell1)
        ell2 = np.exp(log_ell2)
        dlog_ell1 = log_ell1[1] - log_ell1[0]
        dlog_ell2 = log_ell2[1] - log_ell2[0]
        dphi = phi_vals[1] - phi_vals[0]

        # Meshgrid for ell1, ell2, phi
        ell1_grid, ell2_grid, phi_grid = np.meshgrid(ell1, ell2, phi_vals, indexing='ij')

        # Compute ell3
        ell3_grid = np.sqrt(
            ell1_grid**2 + ell2_grid**2 + 2 * ell1_grid * ell2_grid * np.cos(phi_grid)
        )

        # Compute k1, k2, k3
        k1 = ell1_grid / chi
        k2 = ell2_grid / chi
        k3 = ell3_grid / chi
        z_grid = np.full_like(k1, z)

        # Flatten and evaluate bispectrum in one call
        k1f, k2f, k3f, zf = k1.ravel(), k2.ravel(), k3.ravel(), z_grid.ravel()
        B_vals_flat = self.cosmo.bispec_multiplez(k1f, k2f, k3f, zf)
        B_vals = B_vals_flat.reshape(k1.shape)

        # Filter functions
        u1 = uHat(ell1_grid * theta1)
        u2 = uHat(ell2_grid * theta2)
        u3 = uHat(ell3_grid * theta3)

        # Integrand with Jacobian
        integrand = (ell1_grid**2) * (ell2_grid**2) * B_vals * u1 * u2 * u3

        # Integration
        volume_element = dlog_ell1 * dlog_ell2 * dphi
        integral = np.sum(integrand) * volume_element

        # Prefactor
        prefactor = 2 / (8 * np.pi**3)
        return prefactor * integral


# import numpy as np
# from scipy.interpolate import RegularGridInterpolator
# from .apertureStatistics import uHat

# class apertureStatistics_z_dependent:
#     def __init__(self, cosmo, ell_min=1, ell_max=20000, N_k=50, N_z=10):
#         self.cosmo = cosmo
#         self.ell_min = ell_min
#         self.ell_max = ell_max

#         # Precompute the bispectrum over a grid in k1, k2, k3, z
#         self._precompute_bispectrum(N_k=N_k, N_z=N_z)

#     # def _precompute_bispectrum(self, N_k=50, N_z=1):
#     #     # Define k and z grids
#     #     self.k_vals = np.logspace(np.log10(self.ell_min / 3000), np.log10(self.ell_max / 300), N_k)
#     #     self.z_vals = np.linspace(0.01, 3.0, N_z)

#     #     # Allocate bispectrum grid
#     #     B_grid = np.zeros((N_k, N_k, N_k, N_z))

#     #     # Fill the bispectrum grid
#     #     for i, k1 in enumerate(self.k_vals):
#     #         for j, k2 in enumerate(self.k_vals):
#     #             for l, k3 in enumerate(self.k_vals):
#     #                 for m, z in enumerate(self.z_vals):
#     #                     B_grid[i, j, l, m] = self.cosmo.bispec(k1, k2, k3, z)

#     #     # Create interpolator
#     #     self.bispec_interp = RegularGridInterpolator(
#     #         (self.k_vals, self.k_vals, self.k_vals, self.z_vals),
#     #         B_grid,
#     #         bounds_error=False,
#     #         fill_value=0.0
#     #     )

#     def _precompute_bispectrum(self, N_k=50, N_z=1):
#         self.k_vals = np.logspace(np.log10(self.ell_min / 3000), np.log10(self.ell_max / 300), N_k)
#         self.z_vals = np.linspace(0.01, 2.0, N_z)

#         # Create meshgrid of shape (N_k, N_k, N_k, N_z)
#         k1, k2, k3, z = np.meshgrid(
#             self.k_vals, self.k_vals, self.k_vals, self.z_vals, indexing='ij'
#         )

#         # Flatten and pass to vectorized bispec
#         k1f = k1.ravel()
#         k2f = k2.ravel()
#         k3f = k3.ravel()
#         zf = z.ravel()

#         B_flat = self.cosmo.bispec_multiplez(k1f, k2f, k3f, zf)

#         # Reshape back to grid
#         B_grid = B_flat.reshape((N_k, N_k, N_k, N_z))

#         # Store interpolator
#         self.bispec_interp = RegularGridInterpolator(
#             (self.k_vals, self.k_vals, self.k_vals, self.z_vals),
#             B_grid,
#             bounds_error=False,
#             fill_value=0.0
#         )

#     def Map3_fixedgrid_logell(self, theta1, theta2, theta3, z,
#                               N_ell=40, N_phi=60, ell_min=None, ell_max=None):
#         """
#         Compute ⟨Map³⟩ using fixed-grid quadrature with log-spaced ell and interpolated bispectrum.
#         """
#         ell_min = ell_min or self.ell_min
#         ell_max = ell_max or self.ell_max
#         chi = self.cosmo.fk(z)

#         # Log-spaced ell grids and phi grid
#         log_ell1 = np.linspace(np.log(ell_min), np.log(ell_max), N_ell)
#         log_ell2 = np.linspace(np.log(ell_min), np.log(ell_max), N_ell)
#         phi_vals = np.linspace(0, np.pi, N_phi, endpoint=False)

#         ell1 = np.exp(log_ell1)
#         ell2 = np.exp(log_ell2)
#         dlog_ell1 = log_ell1[1] - log_ell1[0]
#         dlog_ell2 = log_ell2[1] - log_ell2[0]
#         dphi = phi_vals[1] - phi_vals[0]

#         # 3D meshgrid
#         ell1_grid, ell2_grid, phi_grid = np.meshgrid(ell1, ell2, phi_vals, indexing='ij')
#         ell3_grid = np.sqrt(
#             ell1_grid**2 + ell2_grid**2 + 2 * ell1_grid * ell2_grid * np.cos(phi_grid)
#         )

#         # Convert to k-space
#         k1 = ell1_grid / chi
#         k2 = ell2_grid / chi
#         k3 = ell3_grid / chi
#         z_grid = np.full_like(k1, z)

#         # Interpolated bispectrum
#         pts = np.stack([k1, k2, k3, z_grid], axis=-1)
#         B_vals = self.bispec_interp(pts)

#         # Evaluate uHat filter functions
#         u1 = uHat(ell1_grid * theta1)
#         u2 = uHat(ell2_grid * theta2)
#         u3 = uHat(ell3_grid * theta3)

#         # Full integrand with Jacobian
#         integrand = (ell1_grid**2) * (ell2_grid**2) * B_vals * u1 * u2 * u3

#         # Numerical integration
#         volume_element = dlog_ell1 * dlog_ell2 * dphi
#         integral = np.sum(integrand) * volume_element
#         prefactor = 2 / (8 * np.pi**3)
#         return prefactor * integral