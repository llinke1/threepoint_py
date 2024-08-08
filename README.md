# threepoint_py

This code contains a python implementation of the bihalofit bispectrum model (Takahashi+ 2012). It is based on the code https://github.com/sheydenreich/threepoint by Sven Heydenreich and collaborators.

Installation is possible via
`pip install .`

Prerequisites are `numpy`, `scipy` and `numba`. 

Currently the code can only calculate the matter bispectrum and the (2D)-lensing bispectrum. Future additions will be the impact of intrinsic alignments (via the model used by e.g. Burger+ 2024) and aperture statistics $\langle M_\mathrm{ap} \rangle^3$ (see e.g. Heydenreich+ 2023).

Contributors:
Laila Linke (laila.linke@uibk.ac.at),
Pierre Burger
