"""<Map^3>(theta, z) integration, as in apertureStatistics_z_dependent.

<Map^3>(theta1, theta2, theta3) = 2 / (2 pi)^3 int dln(ell1) dln(ell2) dphi ell1^2 ell2^2 b(ell1, ell2, phi)
                                  u(ell1 theta1) u(ell2 theta2) u(ell3 theta3),
with ell3 = sqrt(ell1^2 + ell2^2 + 2 ell1 ell2 cos(phi)) and phi in [0, pi] (the factor 2 covers [pi, 2 pi]).
Two routines:
- map3_at_z: fixed grid, trapezoid rule in ln(ell), midpoints in phi (phi = pi, where ell3 can vanish, is never
  evaluated); one bispectrum grid serves all aperture triplets.
- map3_at_z_cubature: adaptive cubature, the 'cubature_eta_relabel' method of the eft branch.
"""
import numpy as np
from cubature import cubature


def uHat(eta):
    """Fourier transform of the aperture filter of Crittenden+ 2002."""
    return 0.5 * eta**2 * np.exp(-0.5 * eta**2)


def ell_phi_grid(thetas, n_ell=100, n_phi=60, eta_min=0.05, eta_max=8.0):
    """Log-spaced ell covering eta = ell theta in [eta_min, eta_max] for all apertures, and phi midpoints in [0, pi]."""
    thetas = np.asarray(thetas, dtype=float)
    ell = np.geomspace(eta_min / thetas.max(), eta_max / thetas.min(), n_ell)
    phi = (np.arange(n_phi) + 0.5) * np.pi / n_phi
    return ell, phi


def map3_from_grid(b, ell, phi, thetas):
    """<Map^3> from a bispectrum on the grid [ell1, ell2, phi].

    Args:
        b: array (len(ell), len(ell), len(phi)).
        ell, phi: grid from ell_phi_grid.
        thetas: aperture radii [rad], shape (3,) or (n, 3).

    Returns:
        <Map^3>, float for one triplet, shape (n,) otherwise.
    """
    thetas = np.asarray(thetas, dtype=float)
    l1, l2, ph = ell[:, None, None], ell[None, :, None], phi[None, None, :]
    l3 = np.sqrt(l1**2 + l2**2 + 2 * l1 * l2 * np.cos(ph))
    w = np.full(len(ell), np.log(ell[1] / ell[0]))
    w[[0, -1]] *= 0.5
    integrand = b * (l1**2 * w[:, None, None]) * (l2**2 * w[None, :, None]) * (np.pi / len(phi))
    out = np.array([np.sum(integrand * uHat(l1 * t1) * uHat(l2 * t2) * uHat(l3 * t3))
                    for t1, t2, t3 in np.atleast_2d(thetas)]) * 2 / (2 * np.pi)**3
    return out[0] if thetas.ndim == 1 else out


def map3_at_z(bispectrum, cosmo, z, thetas, grid=None):
    """<Map^3>(theta, z) of a 3D bispectrum at one redshift, b(ell) = B(ell / chi(z), z).

    Args:
        bispectrum: function (k, phi, z) -> array [k1, k2, phi] in h units, e.g. eft_ia_bispectra.ggi.
        cosmo: cosmo.cosmology_cloelib (for chi(z)).
        z: redshift.
        thetas: aperture radii [rad], shape (3,) or (n, 3).
        grid: (ell, phi); default ell_phi_grid(thetas).
    """
    ell, phi = grid if grid is not None else ell_phi_grid(thetas)
    chi = float(cosmo.comoving_distance(z))
    return map3_from_grid(bispectrum(ell / chi, phi, z), ell, phi, thetas)


def map3_at_z_cubature(bispectrum, cosmo, z, thetas, ell_min=1, ell_max=20000, eta_cut=20, max_eval=100000):
    """<Map^3>(theta, z) by adaptive cubature: 'cubature_eta_relabel' of apertureStatistics_z_dependent
    (threepoint_py branch eft), copied. It integrates over eta = ell theta of the two legs with the larger apertures
    and derives the leg with the smallest aperture (ell_c = |ell_a + ell_b|); deriving a leg with the largest aperture
    leaves the integrand on a thin ridge around phi = pi that the cubature misses.

    Args:
        bispectrum: function (k1, k2, k3, z) -> B for arrays of triangles [h/Mpc],
            e.g. lambda k1, k2, k3, z: eft.triangles('ggi', k1, k2, k3, z).
        cosmo: cosmo.cosmology_cloelib (for chi(z)).
        z: redshift.
        thetas: aperture radii [rad], shape (3,) or (n, 3).
        ell_min, ell_max, eta_cut, max_eval: eta of each integrated leg runs from ell_min theta to
            min(ell_max theta, eta_cut); max_eval integrand evaluations per triplet.
    """
    chi = float(cosmo.comoving_distance(z))
    prefactor = 1.0 / (8.0 * np.pi**3)
    out = []
    for theta1, theta2, theta3 in np.atleast_2d(np.asarray(thetas, dtype=float)):
        thetas3 = (theta1, theta2, theta3)
        ic = 2 - int(np.argmin(thetas3[::-1]))  # derived leg: smallest aperture, on ties the last leg
        ia, ib = [i for i in range(3) if i != ic]
        ta, tb = thetas3[ia], thetas3[ib]

        def integrand_eta(x):
            eta_a, eta_b, phi = x.T
            ells = [None, None, None]
            ells[ia] = eta_a / ta
            ells[ib] = eta_b / tb
            ells[ic] = np.sqrt(ells[ia]**2 + ells[ib]**2 + 2.0 * ells[ia] * ells[ib] * np.cos(phi))
            ell1, ell2, ell3 = ells
            B = np.asarray(bispectrum(ell1 / chi, ell2 / chi, ell3 / chi, z))
            return (ells[ia] * ells[ib] / (ta * tb)) * B \
                   * uHat(ell1 * theta1) * uHat(ell2 * theta2) * uHat(ell3 * theta3)

        result, _ = cubature(
            integrand_eta, ndim=3, fdim=1,
            xmin=np.array([ell_min * ta, ell_min * tb, 0.0]),
            xmax=np.array([min(ell_max * ta, eta_cut), min(ell_max * tb, eta_cut), np.pi]),
            maxEval=max_eval, vectorized=True
        )
        out.append(2.0 * result[0] * prefactor)
    return out[0] if np.ndim(thetas) == 1 else np.array(out)
