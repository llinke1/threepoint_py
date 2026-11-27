# threepoint_py
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19072610.svg)](https://doi.org/10.5281/zenodo.19072610)

`threepoint_py` models the third-order aperture statistics $\langle M_\mathrm{ap}^3\rangle$ of weak lensing. It computes $\langle M_\mathrm{ap}^3\rangle(\theta, z)$ at each redshift, separately for the matter bispectrum (dark matter only) and the intrinsic-alignment bispectra, and integrates over a source redshift distribution $n(z)$. It is based on [threepoint](https://github.com/sheydenreich/threepoint) by Sven Heydenreich and collaborators.

## Installation

```
pip install .
```

or `pip install -e .` to work in the repository. Both compile the C code of BiHalofit and need a C compiler (on macOS the Xcode command line tools, `xcode-select --install`). pip installs the dependencies `numpy`, `jax`, `interpax`, `cloelib[camb]` and `cubature`.

## Modules

- `cosmo.py`, `cosmology_cloelib`: growth factor, comoving distance and linear / non-linear $P(k, z)$ from cloelib (CAMB), splined with interpax.
- `bispectra_dmo.py`, `BispectrumDMO`: non-linear matter bispectrum GGG of BiHalofit (Takahashi et al. 2020, arXiv:1911.07886), computed in C.
- `bispectra_ia.py`, `eft_ia_bispectra`: tree-level EFT intrinsic-alignment bispectra GGI, GII and III (arXiv:2504.10009).
- `integration_temp.py`, `map3_at_z` and `map3_at_z_cubature`: $\langle M_\mathrm{ap}^3\rangle(\theta, z)$ of a bispectrum at one redshift, on a fixed $(\ell_1, \ell_2, \phi)$ grid or by adaptive cubature.
- `map3_redshift.py`, `map3_redshift`: the redshift integral to $\langle M_\mathrm{ap}^3\rangle(\theta)$ for one source $n(z)$.

Units are $k$ in $h$/Mpc, distances in Mpc/$h$, bispectra in (Mpc/$h$)$^6$ and aperture radii in radians.

## Usage

```python
import numpy as np
import threepoint_py as tp

# kmax has to cover k = ell / chi of the aperture integrals
cosmo = tp.cosmology_cloelib(h=0.6727, sigma8=0.831, OmB=0.0492, OmC=0.2664, nS=0.9645, kmax=400.0)
eft = tp.eft_ia_bispectra(cosmo, bk=1.0, bkk=-1.0, bdk=1/3, bt=2.5)

thetas = np.deg2rad(np.array([[4, 4, 4], [8, 8, 8], [16, 16, 16]]) / 60)  # one row per aperture triplet
z_nz = np.linspace(0.01, 2.0, 200)
m3 = tp.map3_redshift(cosmo, z_nz, np.exp(-0.5 * ((z_nz - 0.8) / 0.2)**2))

z = np.linspace(0.03, 2.0, 25)
ggi_z = [tp.map3_at_z(eft.ggi, cosmo, zi, thetas) for zi in z]
ggi = m3.map3(z, ggi_z, 'ggi')
```

The matter term works the same way with `tp.BispectrumDMO(cosmo).ggg` and `'ggg'`, but its lensing kernels reach down to $z = 0$, so its redshift grid should start close to 0 (e.g. `np.linspace(0.005, 2.0, 60)`). The notebook `example_notebooks/example_basic.ipynb` goes through all modules.

The previous version of the code, with the numba implementation of BiHalofit, $\xi_\pm$, COSEBIs and covariances, is in `archive/`.

## Contributors

- Laila Linke (laila.linke@uibk.ac.at)
- Pierre Burger (pierre.burger@uwaterloo.ca)

## Attribution

The code is distributed under the GNU GPL 3.0 license, which allows you to do pretty much all you want with it, provided any resulting codes are distributed with the same license.
If you use the code in a publication, please cite it as:
```
@software{laila_linke_2026_19072610,
  author       = {Laila Linke},
  title        = {llinke1/threepoint_py: First release},
  month        = mar,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.19072610},
  url          = {https://doi.org/10.5281/zenodo.19072610}
}
```
