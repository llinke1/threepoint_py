import numpy as np
from scipy.integrate import nquad


class covs_3D_matter:
    def __init__(self, cosmo, V):
        self.cosmo=cosmo
        self.V=V





    def _Vp(self, k, delK):
        return 4*np.pi**2*k**2*delK

    def _Vb(self, k1, k2, k3, delK1, delK2, delK3):
        return 8*np.pi**2*k1*k2*k3*delK1*delK2*delK3

    def cov_powerspec_PP_single(self, k1, k2, delK, z=0):
        if k1!=k2:
            return 0
        else:
            P=self.cosmo.powerspec(k1, z)
            Vp=self._Vp(k1, delK)

            return 2*(2*np.pi)**3*P**2/self.V/Vp
        
    def cov_bispec_PPP_single(self, k1, k2, k3, k4, k5, k6, delK1, delK2, delK3, z=0):

        tmp=0

        P1=self.cosmo.powerspec(k1, z)
        P2=self.cosmo.powerspec(k2, z)
        P3=self.cosmo.powerspec(k3, z)

        Vb=self._Vb(k1, k2, k3, delK1, delK2, delK3)

        if (k1==k4) & (k2==k5) & (k3==k6):
            tmp+=1
        if (k1==k4) & (k2==k6) & (k3==k5):
            tmp+=1
        if (k1==k5) & (k2==k4) & (k3==k6):
            tmp+=1
        if (k1==k5) & (k2==k6) & (k3==k4):
            tmp+=1
        if (k1==k6) & (k2==k4) & (k3==k5):
            tmp+=1
        if (k1==k6) & (k2==k5) & (k3==k4):
            tmp+=1


        return tmp*(2*np.pi)**3*P1*P2*P3/self.V/Vb
    
    def cov_powerbispec_PB_single(self, k1, k2, k3, k4, delK1, delK2, delK3, delK4, z=0):
        Vp=self._Vp(k1, delK1)
        P=self.cosmo.powerspec(k1, z)
        B=self.cosmo.bispec(k2, k3, k4, z)

        tmp=0

        if k1==k2:
            tmp+=1
        if k1==k3:
            tmp+=1
        if k1==k4:
            tmp+=1

        return 2*tmp*(2*np.pi)**3*P*B/self.V/Vp#


    def cov_powerspec_gauss(self, ks, delKs, z=0):
        
        if len(ks) != len(delKs):
            raise ValueError("Need as many delta ks as ks")

        N=len(ks)

        cov=np.zeros((N,N))

        for i, k in enumerate(ks):
            cov[i,i]=self.cov_powerspec_PP_single(k,k, delKs[i], z)

        return cov
    
    def cov_bispec_gauss(self, ktriplets, delKtriplets, z=0):

        if len(ktriplets) != len(delKtriplets):
            raise ValueError("Need as many delta ks as ks")
        
        if len(ktriplets[0]) != 3:
            raise ValueError("Need 3 values per triplet")
        
        if len(delKtriplets[0]) != 3:
            raise ValueError("Need 3 values per triplet")
        
        N=len(ktriplets)

        cov=np.zeros((N,N))

        for i, ks1 in enumerate(ktriplets):
            for j, ks2 in enumerate(ktriplets):
                cov[i,j]=self.cov_bispec_PPP_single(ks1[0], ks1[1], ks1[2],
                                                    ks2[0], ks2[1], ks2[2],
                                                    delKtriplets[i][0], delKtriplets[i][1], delKtriplets[i][2],
                                                    z)
                
        return cov

    def cov_powerbispec_part1(self, ks, ktriplets, delKs, delKtriplets, z=0):

        N1=len(ks)
        N2=len(ktriplets)

        cov=np.zeros((N1, N2))

        for i, k1 in enumerate(ks):
            for j, ks2 in enumerate(ktriplets):
                cov[i,j]=self.cov_powerbispec_PB_single(k1, ks2[0], ks2[1], ks2[2], delKs[i], delKtriplets[j][0], delKtriplets[j][1], delKtriplets[j, 2], z=z)

        return cov
