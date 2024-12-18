import numpy as np
from pyDOE import lhs
import matplotlib.pyplot as plt

lhs_sample = lhs(8, samples=2000)

priors_params = {
                'Ocdm' : [0.121, 0.35],
                'Ob' : [0.04, 0.06],
                'sigma8' : [0.73, 0.9],
                'M1_z0_cen': [9.00004692, 1.29976369e+01], 
                'M_c': [10.00264643, 1.59959142e+01], 
                'beta': [-0.99969252, 6.99793930e-01], 
                'eta': [-0.69881462, 6.99078333e-01], 
                'theta_inn': [-1.99816647, -2.14770316e-04],
            }
para_names = list(priors_params.keys())
for i in range(len(para_names)):
    lhs_sample[:,i] = lhs_sample[:,i] *  (priors_params[para_names[i]][1]-priors_params[para_names[i]][0]) + priors_params[para_names[i]][0]
    
np.save('outputs/params_4_emualtion_notomo',lhs_sample)

(lhs_sample[:,0]+lhs_sample[:,1]).max(),(lhs_sample[:,0]+lhs_sample[:,1]).min()
