"""Convergence of the z integral in map3_redshift: 80 z over each bin's own n(z) support (n > 1e-6 of its peak)
instead of the default 40 z over the whole n(z) array. Run with the repo's .conda env after run_new.py.

    python run_new_zconv.py [n_cores]
"""
import os
for v in ('MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import sys
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import threepoint_py as tp
from params import COSMO, BIAS, NL, ZS_NZ, TRIPLETS, TOMO_MEANS, nz

TERMS, N_Z = ['ggi', 'gii', 'iii'], 80
_c = _eft = None


def zgrid(b):
    n = nz(b)
    s = ZS_NZ[n > 1e-6 * n.max()]
    return np.linspace(max(s[0], 0.03), s[-1], N_Z)


def init():
    global _c, _eft
    _c = tp.cosmology_cloelib(**COSMO, nonlinear_model='takahashi', kmax=400.0)
    _eft = tp.eft_ia_bispectra(_c, **BIAS, NL=NL)


def task(args):
    term, b, iz = args
    return tp.map3_at_z(getattr(_eft, term), _c, zgrid(b)[iz], TRIPLETS)


if __name__ == '__main__':
    n_cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tasks = [(term, b, iz) for term in TERMS for b in range(len(TOMO_MEANS)) for iz in range(N_Z)]
    with mp.get_context('spawn').Pool(n_cores, initializer=init) as pool:
        flat = np.array(pool.map(task, tasks)).reshape(len(TERMS), len(TOMO_MEANS), N_Z, len(TRIPLETS))
    init()
    out = {}
    for i, term in enumerate(TERMS):
        for b in range(len(TOMO_MEANS)):
            z = zgrid(b)
            w = tp.map3_redshift(_c, ZS_NZ, nz(b)).weight(z, term)
            out[f'map3_{term}_bin{b}'] = np.trapezoid(w[:, None] * flat[i, b], z, axis=0)
            out[f'z_bin{b}'], out[f'w_{term}_bin{b}'], out[f'map3z_{term}_bin{b}'] = z, w, flat[i, b]
    np.savez(os.path.join(HERE, 'new_zconv.npz'), **out)
    print('saved new_zconv.npz', flush=True)
