import ctypes as ct
import os
import sysconfig

import numpy as np
from numpy.ctypeslib import ndpointer

c_over_H0 = 2997.92458  # c / H0 [Mpc/h]


## Link compiled library ##
_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "bihalofit_clib" + sysconfig.get_config_var("EXT_SUFFIX"))
if not os.path.exists(_path):
    raise ImportError("The C library of BiHalofit is not built, run `pip install -e .` in the repository.")
_clib = ct.CDLL(_path)
_ci, _cd, _p_f64 = ct.c_int, ct.c_double, ndpointer(np.float64, flags="C_CONTIGUOUS")
_fit_argtypes = [_cd, _cd, _p_f64, _ci, _p_f64, _cd, _cd, _ci, _p_f64]
_clib.bihalofit_scales.restype = None
_clib.bihalofit_scales.argtypes = [_cd, _cd, _p_f64, _ci, _p_f64]
_clib.bihalofit.restype = _ci
_clib.bihalofit.argtypes = [_p_f64, _ci, _p_f64, _ci, _p_f64, _ci] + _fit_argtypes
_clib.bihalofit_triangles.restype = _ci
_clib.bihalofit_triangles.argtypes = [_p_f64, _p_f64, _p_f64, _ci] + _fit_argtypes


def _as_f64(arr):
    return np.ascontiguousarray(arr, dtype=np.float64)


class BispectrumDMO:
    r"""Nonlinear matter bispectrum of BiHalofit (Takahashi et al. 2020, arXiv:1911.07886).
    Wavenumbers are in h/Mpc and bispectra in (Mpc/h)^6.

    Attributes
    ----------
    cosmo: cosmo.cosmology_cloelib
        Cosmology providing ``pk_lin``, ``dchi_dz``, ``OmM`` and ``nS``.
    kmin: float, optional
        Smallest wavenumber of the table of the linear power spectrum, which extends to the largest one of
        ``cosmo``. Beyond both ends it is continued as a power law. Defaults to ``1e-5``.
    nk: int, optional
        Points of the table, equally spaced in ln k. Spacings below 0.01 keep the error from interpolating
        over the BAO below 0.1 percent. Defaults to ``2000``.
    """

    def __init__(self, cosmo, kmin=1e-5, nk=2000):

        self.cosmo = cosmo
        self.k = np.geomspace(kmin, cosmo.k[-1], nk)
        self.lnk0 = np.log(self.k[0])
        self.dlnk = (np.log(self.k[-1])-self.lnk0)/(nk-1)

    def scales(self, z):
        """R_NL = 1/k_NL in Mpc/h (Eq. B1), n_eff (Eq. B2) and sigma_8 at redshift z."""
        return self._scales(self._lnp(z), z)

    def ggg(self, k, phi, z):
        r"""Bispectrum at redshift z on the grid of triangles whose sides k1 and k2 both run over ``k``.

        :math:`\phi` is the angle between :math:`\mathbf{k}_1` and :math:`\mathbf{k}_2`, so that
        :math:`k_3^2 = k_1^2 + k_2^2 + 2 k_1 k_2 \cos\phi` as in ``eft_ia_bispectra``. At z>10 the tree
        level is returned.

        Parameters
        ----------
        k: numpy.ndarray
            Wavenumbers of the two sides.
        phi: numpy.ndarray
            Angles in radians.
        z: float
            Redshift.

        Returns
        -------
        bk: numpy.ndarray
            Bispectrum of shape (nk, nk, nphi), indexed [k1, k2, phi].
        """
        k, phi = _as_f64(k), _as_f64(phi)
        bk = np.empty((len(k), len(k), len(phi)))
        if _clib.bihalofit(k, len(k), k, len(k), phi, len(phi), *self._fit_args(z), bk):
            raise MemoryError("Allocation of the bihalofit buffers failed.")
        return bk

    def triangles(self, term, k1, k2, k3, z):
        """Bispectrum at redshift z of arbitrary triangles, as needed by ``map3_at_z_cubature``.

        Parameters
        ----------
        term: str
            Has to be ``'ggg'``, for the same call as ``eft_ia_bispectra.triangles``.
        k1, k2, k3: numpy.ndarray
            Sides of the triangles, broadcast against each other.
        z: float
            Redshift.

        Returns
        -------
        bk: numpy.ndarray
            Bispectrum of the broadcast shape of the sides.
        """
        if term != "ggg":
            raise ValueError("BiHalofit only provides the term 'ggg', not '%s'."%term)
        sides = np.broadcast_arrays(*(np.asarray(_, dtype=np.float64) for _ in (k1, k2, k3)))
        k1, k2, k3 = (_as_f64(_.ravel()) for _ in sides)
        bk = np.empty(len(k1))
        if _clib.bihalofit_triangles(k1, k2, k3, len(k1), *self._fit_args(z), bk):
            raise MemoryError("Allocation of the bihalofit buffers failed.")
        return bk.reshape(sides[0].shape)

    def _lnp(self, z):
        """Table of ln P_L at redshift z."""
        return np.log(_as_f64(self.cosmo.pk_lin(self.k, z)))

    def _scales(self, lnp, z):
        """Scales of the table lnp at redshift z."""
        scales = np.zeros(3)
        _clib.bihalofit_scales(self.lnk0, self.dlnk, lnp, len(lnp), scales)
        # The truncated part of sigma^2(R_NL) is suppressed by exp(-(k_max*R_NL)^2)
        if not self.k[-1]*scales[0] > 4.:
            raise ValueError("The table of P_L needs to extend beyond 4 k_NL at z=%g."%z)
        return scales

    def _fit_args(self, z):
        """Arguments of the C functions that follow the triangles, at redshift z."""
        lnp = self._lnp(z)
        # The tree level does not depend on the scales
        scales = self._scales(lnp, z) if z <= 10. else np.array([1., -2., 1.])
        om_z = self.cosmo.OmM*(1.+z)**3*(float(self.cosmo.dchi_dz(z))/c_over_H0)**2
        return self.lnk0, self.dlnk, lnp, len(lnp), scales, om_z, self.cosmo.nS, int(z > 10.)
