import numpy as np

from scipy.interpolate import interp1d
import scipy.integrate as integrate


c_over_H0=2997.92

class limber:
    def __init__(
            self,
            cosmo,
            nzs
    ):
        self.cosmo=cosmo

        self.Ntomo=len(nzs)-1

        self.gs=self.calculateGs(nzs)

        self.zmax=nzs[0, -1]


    def calculateGs(self, nzs):
        
        zs=nzs[0]
        n_redshift_bins=len(zs)
        dz=(zs[-1]-zs[0])/n_redshift_bins

        f_K_array=self.cosmo.fk(zs)
        f_K_array_inv=1.0/f_K_array

        gs=[]

        for i in range(self.Ntomo):
            nz=nzs[i+1]
            norm=np.sum(nz)*dz
            nz/=norm
            g_array=np.zeros(n_redshift_bins)
            for j in range(n_redshift_bins):
                f_K_diff = f_K_array[j:] - f_K_array[j]
                nz_znow = nz[j:]

                integrand = nz_znow * f_K_diff * f_K_array_inv[j:]
                trapezoidal_sum = np.sum(integrand) - 0.5 * (integrand[0] + integrand[-1])

                g_array[j] = trapezoidal_sum * dz    
            
            gs.append(interp1d(zs, g_array))
        return gs

    def integrand_bkappa(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if z<1e-7:
            return 0
        
        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")
        
        g1=self.gs[tomo1](z)
        g2=self.gs[tomo2](z)
        g3=self.gs[tomo3](z)
        f_K=self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g2
        pre3= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g3

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return pre1*pre2*pre3/f_K*dchi_dz*bispec
    
    def bkappa(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        return integrate.quad(self.integrand_bkappa, 0, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3))[0]




            

