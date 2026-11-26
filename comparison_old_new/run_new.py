"""New threepoint_py (cloelib): the same quantities as run_old.py. Run with the repo's .conda env.

    python run_new.py [n_cores]
"""
import os
for v in ('MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import sys
import time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the repo, for threepoint_py
import threepoint_py as tp
from params import COSMO, BIAS, NL, ZS, ZS_NZ, TRIPLETS, TRIPLETS_ARCMIN, TOMO_MEANS, nz

TERMS = ['ggi', 'gii', 'iii']
Z_INT = np.linspace(0.025, ZS_NZ[-1], 40)  # z grid of the integral (k3 = 2 ell_max / chi < kmax from z = 0.024)
_c = _eft = None


def init():
    global _c, _eft
    # 'takahashi' = the halofit of the old code's CCL; kmax covers k3 = 2 ell_max / chi down to z ~ 0.02
    _c = tp.cosmology_cloelib(**COSMO, nonlinear_model='takahashi', kmax=400.0)
    _eft = tp.eft_ia_bispectra(_c, **BIAS, NL=NL)


def per_z(args):  # <Map^3>(theta, z) at one redshift
    term, zi = args
    return tp.map3_at_z(getattr(_eft, term), _c, zi, TRIPLETS)


if __name__ == '__main__':
    n_cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ctx = mp.get_context('spawn')  # cloelib imports jax, which should not be forked
    t0 = time.time()
    # <Map^3>(theta, z) does not depend on n(z): one set per term, on the notebook's z grid and on Z_INT
    tasks = [(term, zi) for term in TERMS for zi in np.concatenate([ZS, Z_INT])]
    with ctx.Pool(n_cores, initializer=init) as pool:
        pz = np.array(pool.map(per_z, tasks)).reshape(len(TERMS), len(ZS) + len(Z_INT), len(TRIPLETS))
    print(f'done in {time.time() - t0:.0f} s', flush=True)
    init()
    out = dict(zs=ZS, triplets_arcmin=TRIPLETS_ARCMIN, om_m0=_c.OmM)
    for i, term in enumerate(TERMS):
        out[f'map3z_{term}'] = pz[i, :len(ZS)]
    for t in range(len(TOMO_MEANS)):
        m = tp.map3_redshift(_c, ZS_NZ, nz(t))
        for k in ('ggg', 'ggi', 'gii', 'iii'):
            out[f'w_{k}_bin{t}'] = m.weight(ZS, k)
        for i, term in enumerate(TERMS):
            out[f'map3_{term}_bin{t}'] = m.map3(Z_INT, pz[i, len(ZS):], term)
    np.savez(os.path.join(HERE, 'new_results.npz'), **out)
    print('saved new_results.npz', flush=True)
