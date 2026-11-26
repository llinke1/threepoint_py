# threepoint_py
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19072610.svg)](https://doi.org/10.5281/zenodo.19072610)

This code models the third-order aperture statistics $\langle M_\mathrm{ap}^3\rangle$ of weak lensing, with the contributions of the matter (dark matter only) and of intrinsic alignments computed separately at each redshift. It is based on the code https://github.com/sheydenreich/threepoint by Sven Heydenreich and collaborators.

The modules of `threepoint_py`:
- `cosmo.py`, `cosmology_cloelib`: growth factor, distances and linear / non-linear $P(k, z)$ from cloelib (CAMB), splined with interpax.
- `bispectra_dmo.py`, `bihalofit_bispectra`: nonlinear matter bispectrum of BiHalofit (Takahashi+ 2020), computed in C.
- `bispectra_ia.py`, `eft_ia_bispectra`: tree-level EFT intrinsic-alignment bispectra GGI, GII and III (arXiv:2504.10009).
- `integration_temp.py`, `map3_at_z`: $\langle M_\mathrm{ap}^3\rangle(\theta, z)$ of a bispectrum at one redshift.
- `map3_redshift.py`, `map3_redshift`: the redshift integral to $\langle M_\mathrm{ap}^3\rangle(\theta)$ for a source $n(z)$.

Units are $k$ in $h$/Mpc and distances in Mpc/$h$. The previous version of the code, with the numba implementation of BiHalofit, $\xi_\pm$, COSEBIs and covariances, is in `archive/`.

Installation is possible via
`pip install .`
or, to work in the repository, `pip install -e .`. Both compile the C code of `bispectra_dmo.py` and need a C compiler, on macOS the Xcode command line tools (`xcode-select --install`). Prerequisites are `numpy`, `jax`, `interpax`, `cloelib[camb]` and `cubature`, which are installed automatically via pip.

Examples for how to use the code are in the notebooks in the folder `example_notebooks/`.


Contributors:
Laila Linke (laila.linke@uibk.ac.at),
Pierre Burger (pierre.burger@uwaterloo.ca)


## Attribution

The code is distributed with a GNU GPL 3.0 license, which allows you to do pretty much all you want with it, provided any resulting codes are distributed with the same license. 
However, if you use the code in a publication, please cite it using:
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
