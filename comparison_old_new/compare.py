"""Old (run_old.py) vs new (run_new.py) threepoint_py: prints the numbers and writes comparison.pdf.

The old IA weights (limber.py, IA_model='EFT') use f_IA = +C1 rho_crit Omega_m(z) / D for GGI and
f_IA = -C1 rho_crit Omega_m(z) / D for GII and III; map3_redshift uses -C1 rho_crit Omega_m0 / D on every IA leg.
to_old(term) is the factor that turns a new weight into the old convention.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from params import TRIPLETS_ARCMIN, ZS, TOMO_MEANS

HERE = os.path.dirname(os.path.abspath(__file__))
old = np.load(os.path.join(HERE, 'old_results.npz'))
new = np.load(os.path.join(HERE, 'new_results.npz'))
PALETTE = ['#0080ff', '#ff8000', '#6e4b68', '#81abc3', '#e6d641', '#c41009', '#6e965a', '#2d107b', '#7827cb', '#7a6fb5']
BIN_COL = [PALETTE[i] for i in (0, 1, 5, 7, 2)]
TRIP_COL = [PALETTE[i] for i in (0, 1, 5, 7, 2, 3)]
TERMS, N_IA, NAME = ['ggi', 'gii', 'iii'], dict(ggi=1, gii=2, iii=3), dict(ggi='GGI', gii='GII', iii='III')
NB, NT = len(TOMO_MEANS), len(TRIPLETS_ARCMIN)
EQ = [i for i, t in enumerate(TRIPLETS_ARCMIN) if np.allclose(t, t[0])]
om_ratio = old['om_m_of_z'] / new['om_m0']  # Omega_m(z) / Omega_m0, old code's Omega_m(z)


def to_old(term):
    return (-1.0 if term == 'ggi' else 1.0) * om_ratio**N_IA[term]


def trip_label(t):
    return r'$\theta$ = ' + ', '.join(f"{x:.1f}'" for x in t)


print('1. <Map^3>(theta, z), new / old - 1 over the 20 z and 6 triplets')
for term in TERMS:
    r = new[f'map3z_{term}'] / old[f'map3z_{term}'] - 1
    print(f'   {NAME[term]}: median |.| {np.median(np.abs(r)):.1e}, max |.| {np.max(np.abs(r)):.1e}')

def n_step(b, z):
    """n(z) as limber.py sees it: interp1d(kind='previous') on the bin centres ZS_NZ."""
    from params import ZS_NZ, nz
    i = np.searchsorted(ZS_NZ, z, side='right') - 1
    return np.where(i >= 0, nz(b)[np.clip(i, 0, None)], 0.0)


def n_lin(b, z):
    from params import ZS_NZ, nz
    return np.interp(z, ZS_NZ, nz(b), left=0.0, right=0.0)


print('2. weights: new converted to the old convention / old - 1, where the old weight > 1e-2 of its maximum')
for term in ['ggg'] + TERMS:
    devs, devs_n = [], []
    for b in range(NB):
        w_old, w_new = old[f'w_{term}_bin{b}'], new[f'w_{term}_bin{b}'] * (1 if term == 'ggg' else to_old(term))
        m = np.abs(w_old) > 1e-2 * np.abs(w_old).max()
        devs.append(np.max(np.abs(w_new[m] / w_old[m] - 1)))
        n_fix = (n_step(b, ZS) / n_lin(b, ZS))**(0 if term == 'ggg' else N_IA[term])
        devs_n.append(np.max(np.abs(w_new[m] * n_fix[m] / w_old[m] - 1)))
    print(f'   {term.upper()}: max per bin ' + ', '.join(f'{d:.1e}' for d in devs)
          + '; with the step interpolation of n(z) taken out: ' + ', '.join(f'{d:.1e}' for d in devs_n))

print('3. z-integrated <Map^3>(theta), new / old (rows: bins, columns: triplets)')
matched = {}
for term in TERMS:
    print(f'   {NAME[term]}')
    for b in range(NB):
        as_is = new[f'map3_{term}_bin{b}'] / old[f'map3_{term}_bin{b}']
        # same z grid and trapezoid as the notebook, new per-z values and weights in the old convention
        mt = np.trapezoid((new[f'w_{term}_bin{b}'] * to_old(term))[:, None] * new[f'map3z_{term}'], ZS, axis=0)
        matched[term, b] = mt / old[f'map3_{term}_bin{b}']
        own_vs_coarse = new[f'map3_{term}_bin{b}'] / np.trapezoid(
            new[f'w_{term}_bin{b}'][:, None] * new[f'map3z_{term}'], ZS, axis=0)
        print(f'     bin {b + 1}: as implemented {np.array2string(as_is, precision=3)}; old convention + old z grid '
              f'{np.array2string(matched[term, b], precision=4)}; new z grid / old z grid {np.array2string(own_vs_coarse, precision=3)}')

print('4. against the converged z integral (new code, 80 z over each bin\'s n(z) support), max |. - 1| over triplets')
fine = np.load(os.path.join(HERE, 'new_zconv.npz'))
from params import COSMO
OmM = COSMO['OmB'] + COSMO['OmC']
ref_new, ref_old = {}, {}
for term in TERMS:
    for b in range(NB):
        z = fine[f'z_bin{b}']
        a3 = (1 + z)**-3
        to_old_fine = (-1.0 if term == 'ggi' else 1.0) * (1 / (OmM + a3 * (1 - OmM)))**N_IA[term]  # (Om(z)/Om0)^n
        ref_new[term, b] = fine[f'map3_{term}_bin{b}']
        ref_old[term, b] = np.trapezoid((fine[f'w_{term}_bin{b}'] * to_old_fine)[:, None]
                                        * fine[f'map3z_{term}_bin{b}'], z, axis=0)
    print(f'   {NAME[term]}: new default z grid / converged: '
          + ', '.join(f'{np.max(np.abs(new[f"map3_{term}_bin{b}"] / ref_new[term, b] - 1)):.1e}' for b in range(NB))
          + ';  old / converged in the old IA convention: '
          + ', '.join(f'{np.median(old[f"map3_{term}_bin{b}"] / ref_old[term, b]):.3f}' for b in range(NB)))

fig, ax = plt.subplots(4, 3, figsize=(13, 14.5))
for j, term in enumerate(TERMS):
    a = ax[0, j]
    for i, t in enumerate(TRIPLETS_ARCMIN):
        a.plot(ZS, new[f'map3z_{term}'][:, i] / old[f'map3z_{term}'][:, i], color=TRIP_COL[i], label=trip_label(t))
    a.set_xlabel('$z$')
    a.set_ylabel(rf'new / old $\langle M_\mathrm{{ap}}^3\rangle_\mathrm{{{NAME[term]}}}(\theta, z)$')

    a = ax[1, j]
    for b in range(NB):
        w_old, w_new = old[f'w_{term}_bin{b}'], new[f'w_{term}_bin{b}']
        m = np.abs(w_old) > 1e-2 * np.abs(w_old).max()
        a.plot(ZS[m], w_new[m] / w_old[m], color=BIN_COL[b], label=rf'bin {b + 1} ($\bar z$ = {TOMO_MEANS[b]:.2f})')
    a.plot(ZS, 1 / to_old(term), 'k--',
           label=r'$\Omega_\mathrm{m,0}/\Omega_\mathrm{m}(z)$ per IA leg, $\times(-1)$ for GGI')
    a.set_xlabel('$z$')
    a.set_ylabel(f'new / old {NAME[term]} weight')

    a = ax[2, j]
    th = TRIPLETS_ARCMIN[EQ, 0]
    for b in range(NB):
        a.plot(th, th * old[f'map3_{term}_bin{b}'][EQ], color=BIN_COL[b], ls='--')
        a.plot(th, th * new[f'map3_{term}_bin{b}'][EQ], color=BIN_COL[b], label=rf'bin {b + 1} ($\bar z$ = {TOMO_MEANS[b]:.2f})')
    a.plot([], [], 'k-', label='new')
    a.plot([], [], 'k--', label='old')
    a.axhline(0, color='grey', lw=0.6)
    a.set_xscale('log')
    a.set_xticks(th, [f'{x:.1f}' for x in th])
    a.set_xticks([], minor=True)
    a.set_xlabel(r'$\theta$ [arcmin] (equal apertures)')
    a.set_ylabel(rf"$\theta\,\langle M_\mathrm{{ap}}^3\rangle_\mathrm{{{NAME[term]}}}$ [arcmin]")

    a = ax[3, j]
    for b in range(NB):
        a.plot(np.arange(NT), new[f'map3_{term}_bin{b}'] / ref_new[term, b], 'o-', color=BIN_COL[b],
               label=rf'bin {b + 1} ($\bar z$ = {TOMO_MEANS[b]:.2f})')
        a.plot(np.arange(NT), old[f'map3_{term}_bin{b}'] / ref_old[term, b], 's--', color=BIN_COL[b])
    a.plot([], [], 'ko-', label='new, default z grid / converged')
    a.plot([], [], 'ks--', label='old / converged in the old IA convention')
    a.set_xticks(np.arange(NT), ["\n".join(f"{x:.1f}'" for x in t) for t in TRIPLETS_ARCMIN], fontsize=8)
    a.set_xlabel(r'$\theta_1, \theta_2, \theta_3$')
    a.set_ylabel(rf'$\langle M_\mathrm{{ap}}^3\rangle_\mathrm{{{NAME[term]}}}$ / converged')
fig.tight_layout()
for r in range(4):  # one legend per row, right of the last column
    ax[r, 2].legend(*ax[r, 0].get_legend_handles_labels(), fontsize=8, loc='center left', bbox_to_anchor=(1.03, 0.5))
fig.savefig(os.path.join(HERE, 'comparison.pdf'), bbox_inches='tight')
print('saved comparison.pdf')
