import numpy as np
from pyDOE import lhs
import matplotlib.pyplot as plt

lhs_sample = lhs(8, samples=2200)

priors_params = {
                'Omega_m': [0.23009, 0.39969],
                'Omega_b': [0.04001, 0.05999],
                'sigma8': [0.73007, 0.89998],
                'M1_z0_cen': [9.00050, 12.99789], 
                'M_c': [10.00919, 15.99716], 
                'beta': [-0.99677, 0.69923], 
                'eta': [-0.69778, 0.19919], 
                'theta_inn': [-1.99980, -0.00021],
            }

para_names = list(priors_params.keys())
for i in range(len(para_names)):
    lhs_sample[:,i] = lhs_sample[:,i] *  (priors_params[para_names[i]][1]-priors_params[para_names[i]][0]) + priors_params[para_names[i]][0]
    
np.savez('/Users/pierreburger/Library/CloudStorage/Dropbox/postdoc_Waterloo/Flamingo/outputs/params_4_emualtion_notomo',samples=lhs_sample,para_names=para_names)


# lhs_sample = lhs(9, samples=2000)

# priors_params = {
#                 'Om' : [0.2, 0.4],
#                 'S8' : [0.75, 0.85],
#                 'w0' : [-1.5,-0.5],
#                 'fb' : [0.10034641, 4.99922698e-01],
#                 'M1_z0_cen': [9.00004692, 1.29976369e+01], 
#                 'M_c': [10.00264643, 1.59959142e+01], 
#                 'beta': [-0.99969252, 6.99793930e-01], 
#                 'eta': [-0.69881462, 6.99078333e-01], 
#                 'theta_inn': [-1.99816647, -2.14770316e-04],
#             }
# para_names = list(priors_params.keys())
# for i in range(len(para_names)):
#     lhs_sample[:,i] = lhs_sample[:,i] *  (priors_params[para_names[i]][1]-priors_params[para_names[i]][0]) + priors_params[para_names[i]][0]
    
# np.save('outputs/params_4_emualtion_notomo_S8w0fb',lhs_sample)

# (lhs_sample[:,0]+lhs_sample[:,1]).max(),(lhs_sample[:,0]+lhs_sample[:,1]).min()
