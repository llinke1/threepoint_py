"""Shared setup for the old vs new comparison, copied from example_IA_Map3_zdependent.ipynb
(old threepoint_py, branch eft, /disks/shear16/vedder/threepoint_py)."""
import numpy as np

COSMO = dict(h=0.6727, sigma8=0.831, OmB=0.0492, OmC=0.3156 - 0.0492, nS=0.9645)
BIAS = dict(bk=1.0, bt=2.5, bkk=-1.0, bdk=1 / 3)
NL = True  # the notebook's setting: non-linear P(k) in the EFT bispectra

# KiDS-Legacy-like Gaussian source bins
TOMO_MEANS = [0.27, 0.44, 0.64, 0.86, 1.03]
TOMO_SIGMAS = [0.07, 0.08, 0.09, 0.10, 0.12]
ZS_NZ = np.linspace(0.01, 1.80, 200)


def nz(i):
    n = np.exp(-0.5 * ((ZS_NZ - TOMO_MEANS[i]) / TOMO_SIGMAS[i])**2)
    return n / np.trapezoid(n, ZS_NZ)


# redshift grid of the notebook's Limber integration
ZS = np.linspace(0.05, 1.5, 20)

# aperture triplets [arcmin]: the notebook's equal ones plus two unequal ones (theta1 >= theta2 >= theta3)
THETAS_EQ = np.geomspace(2, 60, 4)
TRIPLETS_ARCMIN = np.array([[t, t, t] for t in THETAS_EQ] + [[THETAS_EQ[2], THETAS_EQ[1], THETAS_EQ[0]],
                                                             [THETAS_EQ[3], THETAS_EQ[2], THETAS_EQ[1]]])
TRIPLETS = np.deg2rad(TRIPLETS_ARCMIN / 60)
