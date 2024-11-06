# threepoint_py

This code contains a python implementation of the bihalofit bispectrum model (Takahashi+ 2012). It is based on the code https://github.com/sheydenreich/threepoint by Sven Heydenreich and collaborators.

Installation is possible via
`pip install .`

Prerequisites are `numpy`, `scipy` , `numba`, `tensorflow` and `baccoemu`. These are calculated automatically via pip. However, to use the GPU speed-up of `tensorflow` you need to additionally run
`pip install tensorflow[and-cuda]` 

Important: If you are using `tensorflow>=2.16.0` you need to use
```
import os
os.environ['TF_USE_LEGACY_KERAS'] = "1"
```
before importing `threepoint_py`. Previous versions of tensorflow are not available for python 3.12, making this change vital!

The code can calculate the matter power and bispectrum and the (2D)-lensing bispectrum, the impact of intrinsic alignments (via the model used by e.g. Burger+ 2024) and aperture statistics $\langle M_\mathrm{ap}^2\rangle$ and $\langle M_\mathrm{ap}^3 \rangle$ (see e.g. Heydenreich+ 2023). It also includes a baryonification model for the bispectrum based on the BACCO baryonification model (Burger, Aricó, Linke et al, in prep.).
Next developments will be:
- Including COSEBIs calculation

Contributors:
Laila Linke (laila.linke@uibk.ac.at),
Pierre Burger (pierre.burger@uwaterloo.ca)
