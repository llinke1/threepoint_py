import numpy as np

from scipy.interpolate import interp1d
import scipy.integrate as integrate
from .constants import *
import warnings

class limber:
    """
    A class for computing projections of  
    bispectra and power spectra using the Limber approximation.

    Attributes:
    ----------
    cosmo : object
        Cosmology model with functions for calculating distance, growth factor, 
        and matter power spectrum.
    Ntomo : int
        Number of tomographic bins.
    gs : list of function
        List of functions for each tomographic bin that return the lensing 
        kernel g(z) at a given redshift.
    ps : list of function
        List of functions for each tomographic bin that return the redshift 
        distribution p(z) normalized to integrate to 1.
    zmax : float
        Maximum redshift in the analysis.
    zmin : float
        Minimum redshift in the analysis.
    AIA : float, optional
        Amplitude of the intrinsic alignment model (default is None).
    eta : float
        Power-law index for intrinsic alignment evolution (default is 0.0).
    IA_model : str
        Can be "None", "NLA", "NLA-z", "NLA-M"
    """
    def __init__(
            self,
            cosmo,
            nzs,
            IA_model="None",
            A_IA=0,
            B_IA=0,
            deltaZs=None,
            frs=None,
            Mhs=None,
            beta=1
    ):
        """
        Initializes the Limber class with cosmological parameters, redshift 
        distributions, and intrinsic alignment settings.

        Parameters:
        ----------
        cosmo : object
            An object with methods for calculating distance and growth 
            functions in a given cosmology.
        nzs : list
            list of [z, nz] arrays, 1 element per tomo bin
        AIA : float, optional
            Amplitude of the intrinsic alignment model (default is None).
        eta : float, optional
            Power-law index for intrinsic alignment evolution (default is 0.0).
        IA_model : str
            Can be "None", "NLA", "NLA-z", "NLA-M"
        """
        self.cosmo=cosmo
        self._GG_prefactor_const = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM
        self._rho0 = self.cosmo.OmM * rho_critical

        self.Ntomo=len(nzs)

        # Initialize zmin and zmax by checking minimum and maximum values across all nzs entries
        self.zmin= self.cosmo.zmin
        self.zmax = self.cosmo.zmax
        
        # If deltaZs are not given, they are set to zero
        if deltaZs is None:
            deltaZs=np.zeros(len(nzs))

        # Get interpolated nzs
        self.ps=self.calculatePs(nzs, deltaZs)
        
        # Get interpolated gs
        self.gs=self.calculateGs(nzs,deltaZs)
    
    
        # Set intrinsic alignment model
        self.IA_model=IA_model

        if IA_model!="None":
            self.AIA=A_IA

        if IA_model=="NLA-z":
            self.BIA=B_IA
        elif IA_model=="NLA-M":
            self.frs=frs
            self.Mhs=Mhs
            self.beta=beta

    def redshiftScaling_AIA(self, z, zp=0.3):
        return 1+self.BIA*(1+z)/(1+zp)

    def massScaling_AIA(self, fr=0, Mh=0, beta=1, Mp=10**13.5):
        return fr*(Mh/Mp)**beta

    # def calculatePs(self, nzs, deltaZs):
    #     """
    #     Normalizes and interpolates the redshift distributions for each 
    #     tomographic bin.

    #     Parameters:
    #     ----------
    #     nzs : array
    #         2D array of redshift values and distributions for each tomographic 
    #         bin. Should be of form [[zlow1, zhigh1, n1], [zlow2, zhigh2, n2], ...]
    #     deltaZs : array
    #         Array of shifts of mean of redshift distribution

    #     Returns:
    #     -------
    #     ps : list of function
    #         List of functions for p(z) in each tomographic bin (Stepwise!).
    #     """
    #     ps=[]

    #     for i in range(self.Ntomo):

    #         # Shift the n(z) back to "true" values
    #         zlow=nzs[i][0]-deltaZs[i]
    #         zhigh=nzs[i][1]-deltaZs[i]
    #         nz=nzs[i][2]

    #         if np.max(zhigh)>self.zmax:
    #             raise ValueError("The maximal redshift of the provided n(z) is larger than the z_max you set for the redshift integrations. \
    #                              Adjust the z_max parameter of the cosmology object.")
    #         dzs=zhigh-zlow

    #         norm=np.sum(nz*dzs)
    #         nz_=nz/norm

    #         # Define function capturing current values
    #         def p(z, nz=nz_, zlow=zlow, zhigh=zhigh):
    #             mask = (zlow <= z) & (z < zhigh)  # Excludes z == zhigh
    #             values = nz[mask]
    #             if values.size>0:
    #                 return values[0]
    #             else:
    #                 return 0
            
    #         ps.append(np.vectorize(p))
    #     return ps

    from scipy.interpolate import interp1d

    def calculatePs(self, nzs, deltaZs):
        """
        Normalizes and interpolates the redshift distributions for each 
        tomographic bin using fast linear interpolation on bin centers.

        Returns
        -------
        ps : list of interpolating functions p(z)
        """
        ps = []

        for i in range(self.Ntomo):
            # Shift to true redshifts
            zlow = nzs[i][0] - deltaZs[i]
            zhigh = nzs[i][1] - deltaZs[i]
            nz = nzs[i][2]
            dzs = zhigh - zlow

            # Compute bin centers and normalize
            zmid = 0.5 * (zlow + zhigh)
            norm = np.sum(nz * dzs)
            nz_norm = nz / norm

            # Interpolator using 'previous' for step-wise constant behavior
            p_interp = interp1d(zmid, nz_norm, kind="previous", bounds_error=False, fill_value=0.0, assume_sorted=True)
            ps.append(p_interp)

        return ps
    

    # def calculateGs(self, nzs, deltaZs):
    #     """
    #     Computes the lensing efficiency functions for each tomographic bin.
        
    #     Warning:
    #     -------
    #     Requires self.ps to be calculated. 

    #     Returns:
    #     -------
    #     gs : list of function
    #         List of interpolating functions for g(z) in each tomographic bin.
    #     """

    #     if not hasattr(self, 'ps'):
    #         raise AttributeError("Cannot compute Gs because Ps have not yet been computed. Call calculatePs first!")

    #     gs=[]

    #     for i in range(self.Ntomo):
    #         zlow=nzs[i][0]
    #         zhigh=nzs[i][1]
    #         zmid=0.5*(zhigh+zlow)
    #         dzs=zhigh-zlow


    #         f_K_array=self.cosmo.fk(zmid)

    #         N=len(zlow)
    #         g_array=np.zeros(N)
    #         for j in range(N):
    #             for k in range(j, N):
    #                 g_array[j]+=dzs[k]*self.ps[i](zmid[k])*(1-f_K_array[j]/f_K_array[k])
            
    #         def g(z, g_array=g_array, zlow=zlow, zhigh=zhigh):
    #             mask = (zlow <= z) & (z < zhigh)  # Excludes z == zhigh
    #             values = g_array[mask]
    #             if values.size>0:
    #                 return values[0]
    #             elif z>=np.max(zhigh): # If lens redshift is behind source n(z), g is zero
    #                 return 0
    #             elif z<np.min(zlow): # If lens redshift is smaller than smallest source redshift, assign value of smallest source redshift
    #                 return g(np.min(zlow))
    #             else:
    #                 print(z)
    #                 raise ValueError("You are requesting the g(z) at z values outside of the provided ones.")

    #         gs.append(np.vectorize(g))

    #     return gs


    def calculateGs(self, nzs, deltaZs):
        """
        Computes the lensing efficiency functions g(z) for each tomographic bin
        using precomputed integral and fast linear interpolation.
        """
        if not hasattr(self, 'ps'):
            raise AttributeError("Cannot compute Gs because Ps have not yet been computed. Call calculatePs first!")

        gs = []

        for i in range(self.Ntomo):
            # Redshift bin edges
            zlow = nzs[i][0]
            zhigh = nzs[i][1]
            zmid = 0.5 * (zlow + zhigh)
            dzs = zhigh - zlow

            # Evaluate comoving distance
            f_K = self.cosmo.fk(zmid)
            g_array = np.zeros_like(zmid)

            # Compute the integral for each lens redshift z_j
            for j in range(len(zmid)):
                # Use only source bins beyond z_j
                fK_j = f_K[j]
                fK_k = f_K[j:]
                weights = dzs[j:] * self.ps[i](zmid[j:]) * (1 - fK_j / fK_k)
                g_array[j] = np.sum(weights)

            # Interpolate g(z) over zmid
            g_interp = interp1d(zmid, g_array, kind="linear", bounds_error=False, fill_value=0.0, assume_sorted=True)
            gs.append(g_interp)

        return gs       

    def integrand_bkappa(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Calculates the integrand for the bispectrum of convergence, b_kappa.

        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Value of the integrand for b_kappa at the given redshift.
        """
        prefactor=self.prefactor_bkappa(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec
    

    def integrand_bggi(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Calculates the integrand for the galaxy-galaxy-intrinsic bispectrum, 
        b_ggi.
        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Value of the integrand for b_ggi at the given redshift.
        """
        prefactor=self.prefactor_bggi(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec

            

    def integrand_bgii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Calculates the integrand for the galaxy-intrinsic-intrinsic bispectrum, 
        b_gii.
        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Value of the integrand for b_gii at the given redshift.
        """
        prefactor=self.prefactor_bgii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fz(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec

    

    def integrand_biii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Calculates the integrand for the intrinsic-intrinsic-intrinsic bispectrum, 
        b_iii.
        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Value of the integrand for b_iii at the given redshift.
        """
        prefactor=self.prefactor_biii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        f_K=self.cosmo.fk(z)

        bispec=self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z)

        return prefactor*bispec

    
    
    
    

    def bkappa(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrates the convergence bispectrum b_kappa over redshift.

        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Integrated b_kappa value.
        """
        return integrate.quad(self.integrand_bkappa, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=b_proj_epsrel)[0]

    def bggi(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrates the galaxy-galaxy-intrinsic bispectrum over redshift.

        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Integrated b_kappa value.
        """
        return integrate.quad(self.integrand_bggi, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=b_proj_epsrel)[0]

    def bgii(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrates the galaxy-intrinsic-intrinsic bispectrum over redshift.

        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Integrated b_kappa value.
        """
        return integrate.quad(self.integrand_bgii, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=b_proj_epsrel)[0]

    def biii(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrates the intrinsic-intrinsic-intrinsic bispectrum over redshift.

        Parameters:
        ----------
        z : float
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Integrated b_kappa value.
        """
        return integrate.quad(self.integrand_biii, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=b_proj_epsrel)[0]


    def prefactor_bispectrum_all(self, z, tomo1, tomo2, tomo3):

        c_over_H0=c_over_H0*self.cosmo.h

        scalar_input=np.isscalar(z)
        z = np.atleast_1d(z)  # Ensure z is an array
        prefactor = np.zeros_like(z)  # Initialize the result array
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")
        

        # Compute the required values
        g1 = self.gs[tomo1](z)
        if (tomo1==tomo2):
            g2 = g1
        else:
            g2 = self.gs[tomo2](z)
        
        if (tomo1==tomo3):
            g3 = g1
        elif (tomo3==tomo2):
            g3 = g2
        else:
            g3 = self.gs[tomo3](z)

        f_K = self.cosmo.fk(z)
        dchi_dz = (self.cosmo.Einv(z) * c_over_H0)

        pre1 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM \
            * (1 + z) * g1
        if tomo1==tomo2:
            pre2 = pre1
        else:
            pre2 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM \
                * (1 + z) * g2

        if tomo1==tomo3:
            pre3=pre1
        elif tomo3==tomo2:
            pre3=pre2
        else:
            pre3 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM \
                * (1 + z) * g3

        prefactor = pre1 * pre2 * pre3 / f_K * dchi_dz
        
        if self.IA_model=="None":
            return prefactor if not scalar_input else prefactor.item()
        
        p1=self.ps[tomo1](z)/f_K
        if tomo1==tomo2:
            p2=p1
        else:
            p2=self.ps[tomo2](z)/f_K

        if tomo3==tomo1:
            p3=p1
        elif tomo3==tomo2:
            p3=p2
        else:
            p3=self.ps[tomo3](z)/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA1=-self.AIA*C1*rho/D
        fIA2=-self.AIA*C1*rho/D
        fIA3=-self.AIA*C1*rho/D

        if self.IA_model=="NLA-z":
            redshiftScaling=self.redshiftScaling_AIA(z)
            fIA1*=redshiftScaling
            fIA2=fIA1
            fIA3=fIA1

            
        if self.IA_model=="NLA-M":
            massScaling1=self.massScaling_AIA(self.frs[tomo1], self.Mhs[tomo1], self.beta)
            massScaling2=self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)
            massScaling3=self.massScaling_AIA(self.frs[tomo3], self.Mhs[tomo3], self.beta)
            fIA1*=massScaling1
            fIA2*=massScaling2
            fIA3*=massScaling3


        if (tomo1==tomo2) and (tomo1==tomo3):
            prefactor+=3*pre1*pre2*p3/f_K*fIA3
        else:
            # BGGI
            prefactor+=pre1*pre2*p3/f_K*fIA3
            # BGIG
            prefactor+=pre1*p2*pre3/f_K*fIA2
            # BIGG
            prefactor+=p1*pre2*pre3/f_K*fIA1

        if (tomo1==tomo2) and (tomo1==tomo3):
            prefactor+=3*pre1*p2*p3/f_K/dchi_dz*fIA2*fIA3
        else:
            # BGII
            prefactor+=pre1*p2*p3/f_K/dchi_dz*fIA2*fIA3

            # BIGI
            prefactor+=p1*pre2*p3/f_K/dchi_dz*fIA1*fIA3

            # BIIG
            prefactor+=p1*p2*pre3/f_K/dchi_dz*fIA1*fIA2

        # BIII
        prefactor+=p1*p2*p3/f_K/dchi_dz**2*fIA1*fIA2*fIA3

        return prefactor if not scalar_input else prefactor.item()

    def prefactor_bkappa(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        scalar_input=np.isscalar(z)
        z = np.atleast_1d(z)  # Ensure z is an array
        prefactor = np.zeros_like(z)  # Initialize the result array
        mask = z < 1e-7  # Mask for small z values
        
        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return prefactor if not scalar_input else 0  # Return array or scalar
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")
        
        # Compute the required values
        g1 = self.gs[tomo1](z)
        g2 = self.gs[tomo2](z)
        g3 = self.gs[tomo3](z)
        f_K = self.cosmo.fk(z)
        dchi_dz = (self.cosmo.Einv(z) * c_over_H0)

        pre1 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM * (1 + z) * g1
        pre2 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM * (1 + z) * g2
        pre3 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM * (1 + z) * g3

        prefactor = pre1 * pre2 * pre3 / f_K * dchi_dz
        prefactor[mask] = 0  # Apply the mask for small z values

        # Return scalar if the input was scalar
        return prefactor if not scalar_input else prefactor.item()

    

    def prefactor_bggi(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if self.IA_model=="None":
            raise ValueError(f"Intrinsic alignment model defined to 'None'")
        
        
        scalar_input=np.isscalar(z)
        z=np.atleast_1d(z) # Ensure z is an array
        prefactor = np.zeros_like(z)  # Initialize the result array
        mask = z < 1e-7  # Mask for small z values


        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return prefactor if not scalar_input else 0  # Return array or scalar
                
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        g1=self.gs[tomo1](z)
        g2=self.gs[tomo2](z)
        p3=self.ps[tomo3](z)
        f_K = self.cosmo.fk(z)

        
        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g2
        pre3=p3/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        if self.IA_model=="NLA-z":
            redshiftScaling=self.redshiftScaling_AIA(z)
            fIA*=redshiftScaling
        
        if self.IA_model=="NLA-M":
            massScaling=self.massScaling_AIA(self.frs[tomo3], self.Mhs[tomo3], self.beta)
            fIA*=massScaling


        prefactor=pre1*pre2*pre3/f_K*fIA
        prefactor[mask] = 0

        # Return scalar if the input was scalar
        return prefactor if not scalar_input else prefactor.item()

            

    def prefactor_bgii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        scalar_input=np.isscalar(z)
        z=np.atleast_1d(z) # Ensure z is an array
        prefactor = np.zeros_like(z)  # Initialize the result array
        mask = z < 1e-7  # Mask for small z values


        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return prefactor if not scalar_input else 0  # Return array or scalar
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        g1=self.gs[tomo1](z)
        p2=self.ps[tomo2](z)
        p3=self.ps[tomo3](z)
        f_K = self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2= p2/f_K
        pre3= p3/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D

        fIA2=fIA**2
        if self.IA_model=="NLA-z":
            redshiftScaling=self.redshiftScaling_AIA(z)
            fIA2*=redshiftScaling**2
        
        if self.IA_model=="NLA-M":
            massScaling1=self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)
            massScaling2=self.massScaling_AIA(self.frs[tomo3], self.Mhs[tomo3], self.beta)

            fIA2*=massScaling1*massScaling2

        prefactor=pre1*pre2*pre3/f_K/dchi_dz*fIA2
        prefactor[mask] = 0

        # Return scalar if the input was scalar
        return prefactor if not scalar_input else prefactor.item()
    

    def prefactor_biii(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        if self.AIA==None:
            raise ValueError(f"Intrinsic alignment model not defined. Set the member variable AIA of the limber object to a value!")
        scalar_input=np.isscalar(z)
        z=np.atleast_1d(z) # Ensure z is an array
        prefactor = np.zeros_like(z)  # Initialize the result array
        mask = z < 1e-7  # Mask for small z values


        if (ell1 <= 1e-10) or (ell2 <= 1e-10) or (ell3 <= 1e-10):
            return prefactor if not scalar_input else 0  # Return array or scalar
        
        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo) or (tomo3>=self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        p1=self.ps[tomo1](z)
        p2=self.ps[tomo2](z)
        p3=self.ps[tomo3](z)
        f_K = self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        
        pre1= p1/f_K
        pre2= p2/f_K
        pre3= p3/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D
        
        fIA3=fIA**3

        if self.IA_model=="NLA-z":
            redshiftScaling=self.redshiftScaling_AIA(z)
            fIA3*=redshiftScaling**3

        if self.IA_model=="NLA-M":
            massScaling1=self.massScaling_AIA(self.frs[tomo1], self.Mhs[tomo1], self.beta)
            massScaling2=self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)
            massScaling3=self.massScaling_AIA(self.frs[tomo3], self.Mhs[tomo3], self.beta)

            fIA3*=massScaling1*massScaling2*massScaling3

        prefactor=pre1*pre2*pre3/f_K/dchi_dz**2*fIA3
        prefactor[mask] = 0

        # Return scalar if the input was scalar
        return prefactor if not scalar_input else prefactor.item()
    
    
    

    def bispectrum_projected(self, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Integrates the projected bispectrum over redshift.
        
        Parameters:
        ----------
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Projected bispectrum value.
        """
        return integrate.quad(self.integrand_projected, self.zmin, self.zmax, args=(ell1, ell2, ell3, tomo1, tomo2, tomo3), epsrel=b_proj_epsrel)[0]
        
        
    
    
    def integrand_projected(self, z, ell1, ell2, ell3, tomo1, tomo2, tomo3):
        """
        Computes the integrand for the projected bispectrum with contributions 
        from different bispectrum terms based on intrinsic alignments.    
        
        Parameters:
        ----------
        z : float or np.array
            Redshift at which the integrand is evaluated.
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.


        Returns:
        -------
        float
            integrand for full bispectrum
        """
        prefactor = self.prefactor_bkappa(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        z=np.atleast_1d(z) # Ensure that z is array

        
        if self.IA_model!="None":
            prefactor+=self.prefactor_bggi(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)
            prefactor+=self.prefactor_bggi(z, ell1, ell2, ell3, tomo3, tomo1, tomo2)
            prefactor+=self.prefactor_bggi(z, ell1, ell2, ell3, tomo2, tomo3, tomo1)

            prefactor+=self.prefactor_bgii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)
            prefactor+=self.prefactor_bgii(z, ell1, ell2, ell3, tomo3, tomo1, tomo2)
            prefactor+=self.prefactor_bgii(z, ell1, ell2, ell3, tomo2, tomo3, tomo1)

            prefactor+=self.prefactor_biii(z, ell1, ell2, ell3, tomo1, tomo2, tomo3)

        else:
            pass
        
        prefactor=np.atleast_1d(prefactor) # Ensure prefactor is an array

        mask = prefactor>0
        
        result = np.zeros_like(z)
        f_K = self.cosmo.fk(z[mask])
        # result[mask] = prefactor[mask]*self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z[mask])

        if(np.sum(mask)>1):
            result[mask] = prefactor[mask]*self.cosmo.bispec_multiplez(ell1/f_K, ell2/f_K, ell3/f_K, z[mask])
        elif(np.sum(mask)==1):
            result[mask] = prefactor[mask]*self.cosmo.bispec(ell1/f_K, ell2/f_K, ell3/f_K, z[mask])
        else:
            pass
        
        
        return result

    def bispectrum_projected_simps(self, ell1, ell2, ell3, tomo1, tomo2, tomo3, z_points=1000):
        """
        Integrates the projected bispectrum over redshift, handling both scalar and array-based evaluations.

        Parameters:
        ----------
        ell1, ell2, ell3 : float
            Multipole moments for the three sides of the bispectrum triangle.
        tomo1, tomo2, tomo3 : int
            Indices of the tomographic bins.
        z_points : int, optional
            Number of points for integration.

        Returns:
        -------
        float
            Projected bispectrum value
        """
        z_values = np.linspace(self.zmin, self.zmax, z_points)
        dz = z_values[1] - z_values[0]

        integrand = self.integrand_projected(z_values, ell1, ell2, ell3, tomo1, tomo2, tomo3)
 
        
        return np.sum(integrand, axis=0)*dz #integrate.simpson(y=integrand, x=z_values, dx=dz)


    def prefactor_pgg(self, z, ell, tomo1, tomo2):
        """
        Calculates the prefactor for the galaxy-galaxy power spectrum integrand.

        Parameters:
        ----------
        z : float
            Redshift.
        ell : float
            Multipole moment.
        tomo1, tomo2 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Prefactor for the galaxy-galaxy power spectrum.
        """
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
        """
        Calculates the prefactor for the galaxy-intrinsic power spectrum integrand.

        Parameters:
        ----------
        z : float
            Redshift.
        ell : float
            Multipole moment.
        tomo1, tomo2 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Prefactor for the galaxy-intrinsic power spectrum.
        """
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
        f_K = self.cosmo.fk(z)

        
        pre1= 3/2/c_over_H0/c_over_H0*self.cosmo.OmM*(1+z)*g1
        pre2=p2/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D


        if self.IA_model=="NLA-z":
            fIA*=self.redshiftScaling_AIA(z)

        if self.IA_model=="NLA-M":
            massScaling=self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)
            fIA*=massScaling

        return pre1*pre2*fIA
    


    def prefactor_pii(self, z, ell, tomo1, tomo2):
        """
        Calculates the prefactor for the intrinsic-intrinsic power spectrum integrand.

        Parameters:
        ----------
        z : float
            Redshift.
        ell : float
            Multipole moment.
        tomo1, tomo2 : int
            Indices of the tomographic bins.

        Returns:
        -------
        float
            Prefactor for the intrinsic-intrinsic power spectrum.
        """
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
        f_K = self.cosmo.fk(z)
        dchi_dz=(self.cosmo.Einv(z)*c_over_H0)

        pre1= p1/f_K
        pre2= p2/f_K

        D=self.cosmo.D1(z)
        rho=self.cosmo.om_m_of_z(z)*rho_critical
        fIA=-self.AIA*C1*rho/D
        fIA2=fIA**2

        if self.IA_model=="NLA-z":
            fIA2*=self.redshiftScaling_AIA(z)**2

        if self.IA_model=="NLA-M":
            massScaling1=self.massScaling_AIA(self.frs[tomo1], self.Mhs[tomo1], self.beta)
            massScaling2=self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)

            fIA2*=massScaling1*massScaling2

        return pre1*pre2/dchi_dz*fIA2
    
    # def prefactor_powerspectrum_all(self, z, tomo1, tomo2):

    #     scalar_input=np.isscalar(z)
    #     z = np.atleast_1d(z)  # Ensure z is an array
    #     prefactor = np.zeros_like(z)  # Initialize the result array
        
    #     if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo):
    #         raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")
        

    #     # Compute the required values
    #     g1 = self.gs[tomo1](z)
    #     if (tomo1==tomo2):
    #         g2 = g1
    #     else:
    #         g2 = self.gs[tomo2](z)
        

    #     f_K = self.cosmo.fk(z)
    #     dchi_dz = (self.cosmo.Einv(z) * c_over_H0)

    #     pre1 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM * (1 + z) * g1
    #     if tomo1==tomo2:
    #         pre2 = pre1
    #     else:
    #         pre2 = 3 / 2 / c_over_H0 / c_over_H0 * self.cosmo.OmM * (1 + z) * g2


    #     prefactor = pre1 * pre2 * dchi_dz
        
    #     if self.IA_model=="None":
    #         return prefactor if not scalar_input else prefactor.item()
        
    #     p1=self.ps[tomo1](z)/f_K
    #     if tomo1==tomo2:
    #         p2=p1
    #     else:
    #         p2=self.ps[tomo2](z)/f_K


    #     D=self.cosmo.D1(z)
    #     rho=self.cosmo.om_m_of_z(z)*rho_critical
    #     fIA1=-self.AIA*C1*rho/D
    #     fIA2=-self.AIA*C1*rho/D

    #     if self.IA_model=="NLA-z":
    #         redshiftScaling=self.redshiftScaling_AIA(z)
    #         fIA1*=redshiftScaling
    #         fIA2=fIA1

            
    #     if self.IA_model=="NLA-M":
    #         massScaling1=self.massScaling_AIA(self.frs[tomo1], self.Mhs[tomo1], self.beta)
    #         massScaling2=self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)
    #         fIA1*=massScaling1
    #         fIA2*=massScaling2

    #     # PGI
    #     prefactor+=pre1*p2/f_K*fIA2

    #     # PIG
    #     prefactor+=pre2*p1/f_K*fIA1

    #     #PII
    #     prefactor+=p1/f_K*p2/f_K*fIA1*fIA2

    #     return prefactor if not scalar_input else prefactor.item()

    def prefactor_powerspectrum_all(self, z, tomo1, tomo2):
        scalar_input = np.isscalar(z)
        z = np.atleast_1d(z)  # Ensure z is an array
        prefactor = np.zeros_like(z)
        

        if (tomo1 >= self.Ntomo) or (tomo2 >= self.Ntomo):
            raise ValueError(f"Only {self.Ntomo} bins defined! Check which tomo bins you want!")

        # Lensing kernels
        g1 = self.gs[tomo1](z)
        if tomo1 == tomo2:
            g2 = g1
        else:
            g2 = self.gs[tomo2](z)

        f_K = self.cosmo.fk(z)
        dchi_dz = self.cosmo.Einv(z) * c_over_H0

        # GG prefactors
        pre1 = self._GG_prefactor_const * (1 + z) * g1
        if tomo1 == tomo2:
            pre2 = pre1
        else:
            pre2 = self._GG_prefactor_const * (1 + z) * g2

        prefactor = pre1 * pre2 * dchi_dz

        if self.IA_model == "None":
            return prefactor if not scalar_input else prefactor.item()

        # Source distributions
        p1 = self.ps[tomo1](z) / f_K
        if tomo1 == tomo2:
            p2 = p1
        else:
            p2 = self.ps[tomo2](z) / f_K

        # Intrinsic alignment amplitudes
        D = self.cosmo.D1(z)
        fIA1 = -self.AIA * C1 * self._rho0/ D
        fIA2 = -self.AIA * C1 * self._rho0 / D

        if self.IA_model == "NLA-z":
            redshiftScaling = self.redshiftScaling_AIA(z)
            fIA1 *= redshiftScaling
            fIA2 = fIA1

        if self.IA_model == "NLA-M":
            massScaling1 = self.massScaling_AIA(self.frs[tomo1], self.Mhs[tomo1], self.beta)
            massScaling2 = self.massScaling_AIA(self.frs[tomo2], self.Mhs[tomo2], self.beta)
            fIA1 *= massScaling1
            fIA2 *= massScaling2

        # PGI
        prefactor += pre1 * p2 * fIA2
        # PIG
        prefactor += pre2 * p1 * fIA1
        # PII
        prefactor += p1 * p2 * fIA1 * fIA2 / dchi_dz

        return prefactor if not scalar_input else prefactor.item()              





    def powerspectrum_projected(self, ell_array, tomo1, tomo2):
        ell_array = np.atleast_1d(ell_array)
        return np.array([self.powerspectrum_projected_one_ell(ell, tomo1, tomo2) for ell in ell_array])


    

    def integrand_projected_powerspectrum(self, z, ell, tomo1, tomo2):
        """
        Vectorized in z: Accepts scalar or array z.
        Returns array of integrand values matching shape of z.
        """
        z = np.atleast_1d(z)
        
        # Vectorized prefactor (must also return array)
        prefactor = self.prefactor_powerspectrum_all(z, tomo1, tomo2)

        # Compute f_K and ell/f_K for each z
        f_K = self.cosmo.fk(z)
        ell_over_f_K = (ell + 0.5) / f_K

        # Evaluate powerspectrum at all k(z)
        pk = pk = np.array([self.cosmo.powerspec(k, zi) for k, zi in zip(ell_over_f_K, z)])

        result = prefactor * pk

        return result

    def powerspectrum_projected_one_ell(self, ell, tomo1, tomo2, n_quad=64):
        """
        Compute projected power spectrum for one ell using fixed Gauss-Legendre quadrature.
        Ensures integrand is 1D array and returns scalar result.
        """
        xi, wi = np.polynomial.legendre.leggauss(n_quad)
        zmin, zmax = self.zmin, self.zmax
        z = 0.5 * (xi + 1) * (zmax - zmin) + zmin
        dz = 0.5 * (zmax - zmin)

        # Ensure integrand is 1D array of length n_quad
        integrand_vals = self.integrand_projected_powerspectrum(z, ell, tomo1, tomo2)
        integrand_vals = np.atleast_1d(integrand_vals).flatten()  # Ensure shape (n_quad,)

        if integrand_vals.shape != wi.shape:
            raise ValueError(f"Shape mismatch: integrand_vals {integrand_vals.shape}, weights {wi.shape}")

        result = dz * np.dot(wi, integrand_vals)
        return result.item()  # Ensure scalar return

    # FASTER VERSION WITH QUAD
    # I tried parallelizing this, but could not find a way to make it work.
    # def powerspectrum_projected(self, ell_array, tomo1, tomo2):
    #     results = []
    #     ell_array=np.atleast_1d(ell_array)
    #     for ell in ell_array:
    #         result=self.powerspectrum_projected_one_ell(ell, tomo1, tomo2)
    #         results.append(result)
    #     return np.array(results)

    # def powerspectrum_projected_one_ell(self, ell, tomo1, tomo2):
    #     def integrand(z):
    #         return self.integrand_projected_powerspectrum(z, ell, tomo1, tomo2)
    #     result, _ = integrate.quad(integrand, self.zmin, self.zmax, epsrel=p_proj_epsrel, epsabs=1e-10, limit=50)

    #     return result




    # def powerspectrum_projected_one_ell(self, ell, tomo1, tomo2, n_quad=64):
    #     """
    #     Compute projected power spectrum for one ell using fixed Gauss-Legendre quadrature.
        
    #     Parameters
    #     ----------
    #     ell : float
    #         Multipole moment.
    #     tomo1, tomo2 : int
    #         Tomographic bins.
    #     n_quad : int
    #         Number of quadrature points (default: 64).
            
    #     Returns
    #     -------
    #     float
    #         Projected power spectrum at this ell.
    #     """
    #     # Gauss-Legendre points and weights on [-1, 1]
    #     xi, wi = np.polynomial.legendre.leggauss(n_quad)
        
    #     # Map to [zmin, zmax]
    #     zmin, zmax = self.zmin, self.zmax
    #     z = 0.5 * (xi + 1) * (zmax - zmin) + zmin
    #     dz = 0.5 * (zmax - zmin)
        
    #     # Evaluate integrand at all z points (vectorized)
    #     #integrand_vals = np.array([self.integrand_projected_powerspectrum(zi, ell, tomo1, tomo2) for zi in z])
    #     integrand_vals = self.integrand_projected_powerspectrum(z, ell, tomo1, tomo2)
        
    #     # Gauss-Legendre integration
    #     result = dz * np.dot(wi, integrand_vals)
        
    #     return result   
    

    #     prefactor=self.prefactor_powerspectrum_all(z, tomo1, tomo2)
        
    #     # if(prefactor==0):
    #     #     return np.zeros_like(ell)
        
    #     f_K = self.cosmo.fk(z)
    #     ell_over_f_K = (ell+0.5) / f_K
    #     result = prefactor*(self.cosmo.powerspec(ell_over_f_K, z))
    #     return result
    

