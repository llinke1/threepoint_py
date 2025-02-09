import os
os.environ['TF_USE_LEGACY_KERAS'] = "1"

# Import of threepoint package
import threepoint_py

# External imports
import numpy as np
import matplotlib.pyplot as plt

# If you have niceplots installed, use these lines to make the plots prettier. Otherwise, just comment them out
import niceplots as nicepl
nicepl.initPlot()

# Setting up cosmology and doing precomputations of non-linear regime

cosmo=threepoint_py.cosmology_numba(h=0.73, sigma8=0.9, OmB=0.045, OmC=0.25-0.045, nS=1, w=-1, OmL=1-0.25, # Cosmological parameters
                                    zmax=1.5, # Maximal redshift
                                    )


# Setting up redshift distribution n(z) - just a Gaussian around z=1
z=np.linspace(0.001, 1.5, 256)
z_low=z[:-1]
z_high=z[1:]
z_mid=0.5*(z_low+z_high)

nz=np.exp(-(z_mid-1)**2/0.2**2)
nzs=[[z_low, z_high, nz]] # Array with n(zs) for all tomographic bins

# Setting up limber calculation
deltaZs=[0.05] # Shifts in the n(z)
cosmo.baryonify=False
lim=threepoint_py.limber(cosmo, nzs, deltaZs=deltaZs)

# Setting up aperture statistics
apStat=threepoint_py.apertureStatistics(lim, precomputeBispectra=True, precomputePowerspectra=False, z_points=100, nell=32, ell_max=10000, nphi=32)

# Calculating Map3

thetas=[4,8,16,32]
Map3_noBaryons=[]
for theta in thetas:
    print(theta)
    theta_rad=np.deg2rad(theta/60)
    Map3_noBaryons.append(apStat.Map3(theta_rad, theta_rad, theta_rad))

np.savetxt("./outputs/testMap3.dat", np.column_stack([thetas, thetas, thetas, Map3_noBaryons]))

# Plotting

fig, ax=plt.subplots()
ax.loglog(thetas, Map3_noBaryons, ls='', marker='x')

ax.set_xlabel(r'$\theta$ [arcmin]')
ax.set_ylabel(r'$\langle M_\mathrm{ap}^3 \rangle (\theta, \theta, \theta)$')

nicepl.finalizePlot(ax, outputFn="./outputs/testMap3.png", showlegend=False)
