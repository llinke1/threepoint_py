import numpy as np

from scipy.interpolate import interp1d
import scipy.integrate as integrate
from .constants import *

import warnings


class limber:
    def __init__(
            self,
            cosmo,
            nzs,
            AIA=None,
            eta=0.0
    ):
        self.cosmo=cosmo

        self.Ntomo=len(nzs)-1

        self.gs=self.calculateGs(nzs)
        self.ps=self.calculatePs(nzs)

        self.zmax=nzs[0, -1]
        self.zmin=nzs[0, 0]

        self.AIA=AIA
        self.eta=eta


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
            
            gs.append(interp1d(zs, g_array, fill_value=(0,0), bounds_error=False))
        return gs
    

    def calculatePs(self, nzs):

        zs=nzs[0]
        n_redshift_bins=len(zs)
        dz=(zs[-1]-zs[0])/n_redshift_bins

        ps=[]
        for i in range(self.Ntomo):
            nz=nzs[i+1]
            norm=np.sum(nz)*dz
            nz/=norm
            ps.append(interp1d(zs, nz, fill_value=(0,0), bounds_error=False))
        return ps


    def integrand_bkappa(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):

        prefactor=self.prefactor_bkappa(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec
    

    def integrand_bggi(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        prefactor=self.prefactor_bggi(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec

            

    def integrand_bgii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        prefactor=self.prefactor_bgii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec

    

    def integrand_biii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        prefactor=self.prefactor_biii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec

    
    
    
    

    def bkappa(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        return integrate.quad(self.integrand_bkappa, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=epsrel)[0]

    def bggi(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        return integrate.quad(self.integrand_bggi, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=epsrel)[0]

    def bgii(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        return integrate.quad(self.integrand_bgii, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=epsrel)[0]

    def biii(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        return integrate.quad(self.integrand_biii, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=epsrel)[0]


  
    
        
    def prefactor_bkappa(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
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


        return pre1*pre2*pre3/f_K*dchi_dz
    

    def prefactor_bggi(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        
        if z<1e-7:
            return 0
        
        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        g1=self.gs[tomo1](z)
        g2=self.gs[tomo2](z)
        p3=self.ps[tomo3](z)
        f_K=self.cosmo.fk(z)
        
        
        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g2
        pre3=p3/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        return pre1*pre2*pre3/f_K*fIA

            

    def prefactor_bgii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        
        if z<1e-7:
            return 0
        
        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        g1=self.gs[tomo1](z)
        p2=self.ps[tomo2](z)
        p3=self.ps[tomo3](z)
        f_K=self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2= p2/f_K
        pre3= p3/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        return pre1*pre2*pre3/f_K/dchi_dz*fIA*fIA
    

    def prefactor_biii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        
        if z<1e-7:
            return 0
        
        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        p1=self.ps[tomo1](z)
        p2=self.ps[tomo2](z)
        p3=self.ps[tomo3](z)
        f_K=self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        
        pre1= p1/f_K
        pre2= p2/f_K
        pre3= p3/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        return pre1*pre2*pre3/f_K/dchi_dz**2*fIA*fIA*fIA
    
    
    
    def integrand_projected(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        
        prefactor = self.prefactor_bkappa(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)
        
        if (self.AIA!=0) and (self.AIA!=None):
            prefactor+=self.prefactor_bggi(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)
            prefactor+=self.prefactor_bggi(z, ell1, ell2, ell3, tomo3, tomo1, tomo2)
            prefactor+=self.prefactor_bggi(z, ell1, ell2, ell3, tomo2, tomo3, tomo1)

            prefactor+=self.prefactor_bgii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)
            prefactor+=self.prefactor_bgii(z, ell1, ell2, ell3, tomo3, tomo1, tomo2)
            prefactor+=self.prefactor_bgii(z, ell1, ell2, ell3, tomo2, tomo3, tomo1)

            prefactor+=self.prefactor_biii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)
        else:
            pass
        
        
        if(prefactor==0):
            return np.zeros_like(ell1)
        
        f_K=self.cosmo.fk(z)
        result = prefactor*self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)
        return result
        

    def bispectrum_projected(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        return integrate.quad(self.integrand_projected, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=epsrel)[0]
        
        

    def prefactor_pgg(self, z, ell, tomo1, tomo2):
        if z<1e-7:
            return 0
        
        # if ell<=1e-10:
        #     return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")
        
        g1=self.gs[tomo1](z)
        g2=self.gs[tomo2](z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g2
        

        return pre1*pre2*dchi_dz


    def prefactor_pgi(self, z, ell, tomo1, tomo2):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        
        if z<1e-7:
            return 0
        
        # if (ell <= 1e-10):
        #     return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        g1=self.gs[tomo1](z)
        p2=self.ps[tomo2](z)
        f_K=self.cosmo.fk(z)

        
        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2=p2/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        return pre1*pre2*fIA
    


    def prefactor_pii(self, z, ell, tomo1, tomo2):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        
        if z<1e-7:
            return 0
        
        # if (ell <= 1e-10):
        #     return 0
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        p1=self.ps[tomo1](z)
        p2=self.ps[tomo2](z)
        f_K=self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        pre1= p1/f_K
        pre2= p2/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        return pre1*pre2/dchi_dz*fIA*fIA
    


    def integrand_projected_powerspectrum(self, z, ell, tomo1, tomo2):
        
        prefactor = self.prefactor_pgg(z, ell, tomo1, tomo2)
        
        if (self.AIA!=0) and (self.AIA!=None):
            prefactor+=self.prefactor_pgi(z, ell, tomo1, tomo2)
            prefactor+=self.prefactor_pgi(z, ell, tomo2, tomo1)
            prefactor+=self.prefactor_pii(z, ell, tomo1, tomo2)
        else:
            pass
        
        if(prefactor==0):
            return np.zeros_like(ell)
        
        f_K=self.cosmo.fk(z)
        ell_over_f_K = ell / f_K
        result = prefactor*(self.cosmo.powerspec(ell_over_f_K, z))
        return result
    

    def powerspectrum_projected(self, ell, tomo1, tomo2):

        z_points=64
        previous_result = None
        epsrel=1e-2
        # Vectorized simpson integration
        while True:
            z_values = np.linspace(self.zmin, self.zmax, z_points)
            integrand_values = np.array([
                self.integrand_projected_powerspectrum(z, ell, tomo1, tomo2)
                for z in z_values
            ])
            current_result = integrate.simpson(integrand_values, x=z_values, axis=0)
            
            mask=(current_result!=0)

            # Check for convergence if we have a previous result
            if previous_result is not None and np.all(np.abs(current_result[mask] - previous_result[mask])/current_result[mask] < epsrel):
                break
            
            # Update and double the number of points for the next loop
            previous_result = current_result
            z_points *= 2

        return current_result
