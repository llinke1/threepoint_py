"""Old threepoint_py (branch eft): <Map^3>(theta, z) per IA mode, limber.py weights and z-integrated <Map^3>,
as in example_IA_Map3_zdependent.ipynb. Run with bmodes/3pt_venv (threepoint_py = the eft checkout).

    python run_old.py [n_cores]
"""
import os
for v in ('MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[v] = '1'
import sys
import time
from multiprocessing import Pool
import numpy as np
import threepoint_py
from params import COSMO, BIAS, NL, ZS, ZS_NZ, TRIPLETS, TRIPLETS_ARCMIN, TOMO_MEANS, nz

assert threepoint_py.__file__.startswith('/disks/shear16/vedder/threepoint_py/'), threepoint_py.__file__
cosmo = threepoint_py.cosmology_numba(**COSMO, w=-1, OmL=1 - COSMO['OmB'] - COSMO['OmC'], **BIAS, zmax=2.0)
apStat = threepoint_py.apertureStatistics_z_dependent(cosmo, integration_method='cubature_eta')
MODES = ['IGG', 'GIG', 'GGI', 'GII', 'IGI', 'IIG', 'III']


def worker(args):
    mode, iz, it = args
    return apStat.Map3(*TRIPLETS[it], ZS[iz], mode=mode, NL=NL)


if __name__ == '__main__':
    n_cores = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tasks = [(m, iz, it) for m in MODES for iz in range(len(ZS)) for it in range(len(TRIPLETS))]
    t0 = time.time()
    with Pool(n_cores) as pool:
        flat = np.array(pool.map(worker, tasks)).reshape(len(MODES), len(ZS), len(TRIPLETS))
    print(f'{len(tasks)} Map3(theta, z) in {time.time() - t0:.0f} s', flush=True)
    map3_z = {m: flat[i] for i, m in enumerate(MODES)}
    out = dict(zs=ZS, triplets_arcmin=TRIPLETS_ARCMIN, om_m_of_z=cosmo.om_m_of_z(ZS),
               **{f'map3z_{m}': v for m, v in map3_z.items()})
    # permutation sums, the quantity eft_ia_bispectra returns
    out['map3z_ggi'] = map3_z['IGG'] + map3_z['GIG'] + map3_z['GGI']
    out['map3z_gii'] = map3_z['GII'] + map3_z['IGI'] + map3_z['IIG']
    out['map3z_iii'] = map3_z['III']

    zl, zh = ZS_NZ - 0.5 * (ZS_NZ[1] - ZS_NZ[0]), ZS_NZ + 0.5 * (ZS_NZ[1] - ZS_NZ[0])
    lim = threepoint_py.limber(cosmo, [[zl, zh, nz(i)] for i in range(len(TOMO_MEANS))], IA_model='EFT', A_IA=1)
    for t in range(len(TOMO_MEANS)):
        W = {'ggg': np.array([lim.prefactor_bkappa(z, 1, 1, 1, t, t, t) for z in ZS]),
             'ggi': np.array([lim.prefactor_bggi(z, 1, 1, 1, t, t, t) for z in ZS]),
             'gii': np.array([lim.prefactor_bgii(z, 1, 1, 1, t, t, t) for z in ZS]),
             'iii': np.array([lim.prefactor_biii(z, 1, 1, 1, t, t, t) for z in ZS])}
        for term, w in W.items():
            out[f'w_{term}_bin{t}'] = w
            if term != 'ggg':  # the notebook's integral: trapezoid over ZS (auto-bins, so one weight per term)
                out[f'map3_{term}_bin{t}'] = np.trapezoid(w[:, None] * out[f'map3z_{term}'], ZS, axis=0)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'old_results.npz'), **out)
    print('saved old_results.npz', flush=True)
