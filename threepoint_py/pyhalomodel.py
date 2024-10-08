# Standard imports
import numpy as np
import scipy.integrate as integrate
from scipy.interpolate import interp1d as interp
import warnings

# # Project imports
from . import utility as util
from .cosmology import scalefactor_from_redshift, comoving_matter_density

# Parameters
dc_rel_tol = 1e-3    # Relative tolerance for checking 'closeness' of delta_c
Dv_rel_tol = 1e-3    # Relative tolerance for checking 'closeness' of Delta_v
Tinker_z_dep = False # Use redshift-dependent parameters for Tinker formula (only calibrated for M200)
Tinker_PBS = False   # Get the bias from the peak-background split, rather than using the calibrated formula

# Halo-model integration scheme for integration in nu
halo_integration = integrate.trapezoid

# W(k) integration scheme integration in r
win_integration = integrate.quad
nr_win_integration = 1+2**8 # Number of points in r (sample methods)
eps_win_integration = 1e-3 # Integration accuracy (continuous methods)

# Mass function
eps_deriv_mf = 1e-3 # R -> dR for numerical sigma derivative

# beta_NL
do_I11 = True     # Compute and add low M1 and M2 portion of the integral
do_I12_I21 = True # Compute and add low M1 or low M2 portion of the integral

### Class definition ###

class model():
    '''
    Class for halo model
    '''
    def __init__(self, z:float, Om_m:float, name='Tinker et al. (2010)', Dv=200., dc=1.686, verbose=False):
        '''
        Class initialisation; configures mass function and halo bias.
        Args:
            z: Redshift
            Om_m: Cosmological matter density
            name: Name of halo model, one of:
                'Press & Schecter (1974)'
                'Sheth & Tormen (1999)'
                'Sheth, Mo & Tormen (2001)'
                'Tinker et al. (2010)'
                'Despali et al. (2016)'
            Dv: Halo overdensity definition
            dc: Halo linear collapse threshold
            verbose: Verbosity
        '''
        # Store internal variables
        self.z = z
        self.a = scalefactor_from_redshift(z)
        self.Om_m = Om_m
        self.name = name
        self.dc = dc
        self.Dv = Dv
        self.rhom = comoving_matter_density(Om_m)

        # Write to screen
        if verbose:
            print('Initialising halo model')
            print('Halo model:', self.name)
            print('Redshift: %1.3f'%(self.z))
            print('Scale factor: %1.3f'%(self.a))
            print('Omega_m(z=0): %1.3f'%(self.Om_m))
            print('delta_c: %1.4f'%(self.dc))
            print('Delta_v: %4.1f'%(self.Dv))

        # Initialise mass functions
        if name == 'Press & Schecter (1974)':
            # No initialisation required for Press & Schecter (1974)
            pass
        elif name in ['Sheth & Tormen (1999)', 'Sheth, Mo & Tormen (2001)']:
            # Sheth & Tormen (1999; https://arxiv.org/abs/astro-ph/9901122)
            # Virial halo definition
            from scipy.special import gamma as Gamma
            p = 0.3
            q = 0.707
            self.p_ST = p; self.q_ST = q
            self.A_ST = np.sqrt(2.*q)/(np.sqrt(np.pi)+Gamma(0.5-p)/2**p) # A ~ 0.2161
            if verbose:
                print('p: %1.3f; q: %1.3f; A: %1.4f'%(self.p_ST, self.q_ST, self.A_ST))
            if name in ['Sheth, Mo & Tormen (2001)']:
                self.a_SMT = 0.707
                self.b_SMT = 0.5
                self.c_SMT = 0.6
                if verbose:
                    print('a: %1.3f; b: %1.3f; c: %1.3f'%(self.a_SMT, self.b_SMT, self.c_SMT))
        elif name in ['Despali et al. (2016)']:
            # Despali et al. (2016; https://arxiv.org/abs/1507.05627)
            # Note that this mass function is not correctly normalised
            # Virial halo definition
            self.p_ST = 0.2536
            self.q_ST = 0.7689
            self.A_ST = 0.3295*np.sqrt(2.*self.q_ST/np.pi) # Careful with factors of sqrt(2q/pi) in normalisation
            if verbose:
                print('p: %1.3f; q: %1.3f; A: %1.4f'%(self.p_ST, self.q_ST, self.A_ST))
        elif name in ['Tinker et al. (2010)']:
            # Tinker et al. (2010; https://arxiv.org/abs/1001.3162)
            # A range of Delta_v are available, interpolate/extrapolate between them
            from math import isclose
            Dv_array = np.array([200., 300., 400., 600., 800., 1200., 1600, 2400., 3200.])
            # Check Delta_v and delta_c values
            # if (Dv < Dv_array[0]) or (Dv > Dv_array[-1]):
            #     print('Dv:', Dv)
            #     warnings.warn('Dv is outside supported range for Tinker et al. (2010)', RuntimeWarning)
            # if not isclose(dc, 1.686, rel_tol=dc_rel_tol):
            #     print('dc:', dc)
            #     warnings.warn('dc = 1.686 assumed in Tinker et al. (2010)', RuntimeWarning)
            # Mass function from Table 4
            logDv = np.log(self.Dv)
            logDv_array = np.log(Dv_array)
            alpha_array = np.array([0.368, 0.363, 0.385, 0.389, 0.393, 0.365, 0.379, 0.355, 0.327])
            beta_array = np.array([0.589, 0.585, 0.544, 0.543, 0.564, 0.623, 0.637, 0.673, 0.702])
            gamma_array = np.array([0.864, 0.922, 0.987, 1.09, 1.20, 1.34, 1.50, 1.68, 1.81])
            phi_array = np.array([-0.729, -0.789, -0.910, -1.05, -1.20, -1.26, -1.45, -1.50, -1.49])
            eta_array = np.array([-0.243, -0.261, -0.261, -0.273, -0.278, -0.301, -0.301, -0.319, -0.336])
            alpha = interp(logDv_array, alpha_array, fill_value='extrapolate')(logDv) # Linear interpolation/extrapolation
            beta = interp(logDv_array, beta_array, fill_value='extrapolate')(logDv)
            gamma = interp(logDv_array, gamma_array, fill_value='extrapolate')(logDv)
            phi = interp(logDv_array, phi_array, fill_value='extrapolate')(logDv)
            eta = interp(logDv_array, eta_array, fill_value='extrapolate')(logDv)
            if Tinker_z_dep: # Redshift dependence from equations (9-12); only calibrated for M200
                beta *= (1.+z)**0.20
                gamma *= (1.+z)**-0.01
                phi *= (1.+z)**-0.08
                eta *= (1.+z)**0.27
            self.alpha_Tinker = alpha
            self.beta_Tinker = beta
            self.gamma_Tinker = gamma
            self.phi_Tinker = phi
            self.eta_Tinker = eta
            if verbose:
                print('alpha: %1.3f; beta: %1.3f; gamma: %1.3f; phi: %1.3f; eta: %1.3f'%(alpha, beta, gamma, phi, eta))
            # Calibrated halo bias parameters (not from peak-background split) from Table 2
            y = np.log10(self.Dv)
            exp = np.exp(-(4./y)**4)
            self.A_Tinker = 1.+0.24*y*exp
            self.a_Tinker = 0.44*y-0.88
            self.B_Tinker = 0.183
            self.b_Tinker = 1.5
            self.C_Tinker = 0.019+0.107*y+0.19*exp
            self.c_Tinker = 2.4
            if verbose:
                print('A: %1.3f; a: %1.3f'%(self.A_Tinker, self.a_Tinker))
                print('B: %1.3f; b: %1.3f'%(self.B_Tinker, self.b_Tinker))
                print('C: %1.3f; c: %1.3f'%(self.C_Tinker, self.c_Tinker))
        else:
            raise ValueError('Halo model not recognised')
        if verbose:
            print()


    def __str__(self):
        print('Halo model:', self.name)
        print('Scale factor: %1.3f'%(self.a))
        print('Redshift: %1.3f'%(self.z))
        print('Omega_m(z=0): %1.3f'%(self.Om_m))
        print('delta_c: %1.4f'%(self.dc))
        print('Delta_v: %4.1f'%(self.Dv))
        if self.name != 'Press & Schecter (1974)':
            print('Parameters:')
        if self.name in ['Sheth & Tormen (1999)', 'Sheth, Mo & Tormen (2001)', 'Despali et al. (2016)']:
            print('p: %1.3f; q: %1.3f; A: %1.4f'%(self.p_ST, self.q_ST, self.A_ST))
            if self.name in ['Sheth, Mo & Tormen (2001)']:
                print('a: %1.3f; b: %1.3f; c: %1.3f'%(self.a_SMT, self.b_SMT, self.c_SMT))
        elif self.name in ['Tinker et al. (2010)']:
            print('alpha: %1.3f; beta: %1.3f; gamma: %1.3f; phi: %1.3f; eta: %1.3f'
                %(self.alpha_Tinker, self.beta_Tinker, self.gamma_Tinker, self.phi_Tinker, self.eta_Tinker))
            print('A: %1.3f; a: %1.3f'%(self.A_Tinker, self.a_Tinker))
            print('B: %1.3f; b: %1.3f'%(self.B_Tinker, self.b_Tinker))
            print('C: %1.3f; c: %1.3f'%(self.C_Tinker, self.c_Tinker))
        return ''


    def _mass_function_nu(self, nu:np.ndarray) -> np.ndarray:
        '''
        Halo mass function g(nu) with nu=delta_c/sigma(M)
        Integral of g(nu) over all nu is unity
        '''
        if self.name == 'Press & Schecter (1974)':
            return np.sqrt(2./np.pi)*np.exp(-(nu**2)/2.)
        elif self.name in ['Sheth & Tormen (1999)', 'Sheth, Mo & Tormen (2001)', 'Despali et al. (2016)']:
            A = self.A_ST; q = self.q_ST; p = self.p_ST
            return A*(1.+((q*nu**2)**(-p)))*np.exp(-q*nu**2/2.)
        elif self.name == 'Tinker et al. (2010)':
            alpha = self.alpha_Tinker
            beta = self.beta_Tinker
            gamma = self.gamma_Tinker
            phi = self.phi_Tinker
            eta = self.eta_Tinker
            f1 = 1.+(beta*nu)**(-2.*phi)
            f2 = nu**(2.*eta)
            f3 = np.exp(-gamma*nu**2/2.)
            return alpha*f1*f2*f3
        else:
            raise ValueError('Halo model not recognised in mass_function')


    def _linear_bias_nu(self, nu:np.ndarray) -> np.ndarray:
        '''
        Halo linear bias b(nu) with nu=delta_c/sigma(M)
        Integral of b(nu)*g(nu) over all nu is unity
        '''
        if self.name == 'Press & Schecter (1974)':
            return 1.+(nu**2-1.)/self.dc
        elif self.name in ['Sheth & Tormen (1999)', 'Despali et al. (2016)']:
            p = self.p_ST; q = self.q_ST
            return 1.+(q*(nu**2)-1.+2.*p/(1.+(q*nu**2)**p))/self.dc
        elif self.name == 'Sheth, Mo & Tormen (2001)':
            a = self.a_SMT; b = self.b_SMT; c = self.c_SMT
            anu2 = a*nu**2
            f1 = np.sqrt(a)*anu2
            f2 = np.sqrt(a)*b*anu2**(1.-c)
            f3 = anu2**c
            f4 = anu2**c+b*(1.-c)*(1.-c/2.)
            return 1.+(f1+f2-f3/f4)/(self.dc*np.sqrt(a))
        elif self.name == 'Tinker et al. (2010)':
            if Tinker_PBS:
                beta = self.beta_Tinker; gamma = self.gamma_Tinker
                phi = self.phi_Tinker; eta = self.eta_Tinker
                f1 = (gamma*nu**2-(1.+2.*eta))/self.dc
                f2 = (2.*phi/self.dc)/(1.+(beta*nu)**(2.*phi))
                return 1.+f1+f2
            else:
                A = self.A_Tinker; a = self.a_Tinker
                B = self.B_Tinker; b = self.b_Tinker
                C = self.C_Tinker; c = self.c_Tinker
                fA = A*nu**a/(nu**a+self.dc**a)
                fB = B*nu**b
                fC = C*nu**c
                return 1.-fA+fB+fC
        else:
            raise ValueError('Halo model not recognised in linear_bias')


    def mass_function(self, M:np.ndarray, sigmaM:np.ndarray) -> np.ndarray:
        '''
        Calculates the halo mass function as a function of halo mass
        This is the comoving number-density of haloes per halo mass
        Sometimes referred to as n(M) or dn/dM in the literature
        Args:
            M: Halo masses [Msun/h]
            sigmaM: Standard deviation in overdensity on mass scale M
        '''
        F = self.multiplicity_function(M, sigmaM)
        return F*self.rhom/M**2


    def multiplicity_function(self, M:np.ndarray, sigmaM:np.ndarray) -> np.ndarray:
        '''
        Calculates M^2 n(M) / rhobar, the so-called halo multiplicity function
        Note that this is dimensionless
        Args:
            M: Halo masses [Msun/h]
            sigmaM(M): Standard deviation in overdensity on mass scale M
        '''
        nu = self._peak_height(M, sigmaM)
        R = self.Lagrangian_radius(M)
        deriv = np.zeros(len(R))
        logR, logsigmaM = np.log(R), np.log(sigmaM)
        for iR, _logR in enumerate(logR): # TODO: Avoid loop with a vectorised function here
            deriv[iR] = 2.*util.derivative_from_samples(_logR, logR, logsigmaM)
        #dlnsigma2_dlnR = 2.*util.derivative_from_samples(np.log(R), np.log(R), np.log(sigmas)) # Does not work
        dnu_dlnm = -(nu/6.)*deriv
        return self._mass_function_nu(nu)*dnu_dlnm


    def linear_bias(self, M:np.ndarray, sigmaM:np.ndarray) -> np.ndarray:
        '''
        Calculates the linear halo bias as a function of halo mass
        Args:
            M: Halo masses [Msun/h]
            sigmaM(M): Standard deviation in overdensity on mass scale M
        '''
        nu = self._peak_height(M, sigmaM)
        return self._linear_bias_nu(nu)


    def Lagrangian_radius(self, M:np.ndarray) -> np.ndarray:
        '''
        Radius [Mpc/h] of a sphere containing mass M in a homogeneous universe
        Args:
            M: Halo masses [Msun/h]
        '''
        return np.cbrt(3.*M/(4.*np.pi*comoving_matter_density(self.Om_m)))


    def average(self, M:np.ndarray, sigmaM:np.ndarray, func:np.ndarray) -> np.ndarray:
        '''
        Calculate the mean of some f(M) over halo mass <f>: int f(M)n(M)dM where n(M) = dn/dM in some notations.
        Note that the units of n(M) are [(Msun/h)^{-1} (Mpc/h)^{-3}] so the units of the result are [f (Mpc/h)^{-3}].
        This corresponds to the mean of f(M) over haloes, weighted by their mass.
        Common use cases:
            <M> = rho: The mean matter density in the universe
            <M/rho> = 1: over all halo mass (equivalent to int g(nu)dnu = 1)
            <M^2/rho> = M_NL: non-linear halo mass that maximall contributes to one-halo term (not M*)
            <(M/rho)^2> = P_1h(k->0): amplitude of the one-halo term in the matter-matter spectrum [(Mpc/h)^3]
            <b(M)M/rho> = 1: over all halo mass (equivalent to int g(nu)b(nu)dnu = 1)
            <N(M)> = rhog: with N the number of galaxies in each halo of mass M; gives mean number density of galaxies, rhog
            <b(M)N(M)>/<N(M)> = bg: with N the number of galaxies in each halo of mass M; gives mean bias of galaxies, bg
        Args:
            M: Halo masses [Msun/h]
            sigmaM(M): Standard deviation in overdensity on mass scale M
            func(M): Function values, evaluated at M, of which to calculate mean
        '''
        if not util.is_array_monotonic(M): raise ValueError('Halo mass array must be increasing monotonically')
        nu = self._peak_height(M, sigmaM) # TODO: Raise error if nu[0] isn't << 1? or nu[-1] isn't >> 1?
        integrand = (func/M)*self._mass_function_nu(nu)
        return halo_integration(integrand, nu)*self.rhom


    def power_spectrum(self, k:np.ndarray, Pk_lin:np.ndarray, M:np.ndarray, sigmaM:np.ndarray, profiles:dict, 
                       beta=None, simple_twohalo=False, subtract_shotnoise=True, correct_discrete=True, 
                       k_trunc=None, verbose=False) -> tuple:
        '''
        Computes power spectra given that halo model. Returns the two-halo, one-halo and sum terms.
        Args:
            k: Comoving wavenumbers [h/Mpc]
            Pk_lin(k): Linear power at each wavenumber [(Mpc/h)^3]
            M: Halo masses [Msun/h]
            sigmaM(M): Standard deviation of density field at scale corresponding to halo mass M
            profiles: Halo profiles from halo_profile class and corresponding field names
            beta(k, M1, M2): Optional array of beta_NL values at points M, M, k
            simple_twohalo: Should the scale-dependence of the two-halo term be ignored?
            subtract_shotnoise: Should shot noise be subtracted from discrete spectra?
            correct_discrete: Properly treat discrete tracers with <N(N-1)> rather than <N^2>?
            k_trunc: None or wavenumber [h/Mpc] at which to truncate the one-halo term at large scales
            verbose: verbosity
        '''
        from time import time
        if verbose: t_start = time() # Initial time

        # Checks
        if simple_twohalo and (beta is not None): raise ValueError('A simple two-halo term is not compatible with non-linear halo bias')
        if not util.is_array_monotonic(M): raise ValueError('Halo mass array must be increasing monotonically')
        if not isinstance(profiles, dict): raise TypeError('profiles must be a dictionary')
        for profile in profiles.values():
            if (k != profile.k).all(): raise ValueError('k arrays must all be identical to those in profiles')
            if (M != profile.M).all(): raise ValueError('Mass arrays must be identical to those in profiles')

        # Create arrays of nu values that correspond to the halo mass
        nu = self._peak_height(M, sigmaM) # TODO: Raise error if nu[0] isn't << 1? or nu[-1] isn't >> 1?

        # Useful information
        if verbose:
            print('Redshift:', self.z)
            print('Halo mass range [log10(Msun/h)]:', np.log10(M[0]), np.log10(M[-1]))
            print('Peak height range:', nu[0], nu[-1])
            print('Number of integration points:', len(nu))

        # Calculate the missing halo-bias from the low-mass part of the integral
        A = 1.-integrate.quad(lambda nu: self._mass_function_nu(nu)*self._linear_bias_nu(nu), nu[0], np.inf)[0]
        if verbose: print('Missing halo-bias-mass from the low-mass end of the two-halo integrand:', A)
        if A < 0.:  warnings.warn('Warning: Mass function/bias correction is negative!', RuntimeWarning)

        # Shot noise calculations
        Pk_SN = {}
        for name, profile in profiles.items():
            Pk_SN[name] = self._Pk_1h(M, nu, profile.amplitude/profile.normalisation**2) if profile.discrete_tracer else 0.

        # Fill arrays for results
        Pk_2h_dict, Pk_1h_dict, Pk_hm_dict = {}, {}, {}
        Pk_2h, Pk_1h = np.zeros_like(k), np.zeros_like(k)

        # Loop over halo profiles/fields
        for iu, (name_u, profile_u) in enumerate(profiles.items()): 
            for iv, (name_v, profile_v) in enumerate(profiles.items()):

                # Naming conventions
                power_name = name_u+'-'+name_v # Name for this two-point combination
                reverse_name = name_v+'-'+name_u # Reverse name to avoid double computations for cross terms

                # Two-halo term if scale-dependence ignored
                if simple_twohalo:
                    Pk_2h = self._Pk_2h(Pk_lin, M, nu, 
                                        profile_u.amplitude/profile_u.normalisation, 
                                        profile_v.amplitude/profile_v.normalisation,
                                        profile_u.mass_tracer, profile_v.mass_tracer, A)

                # Power calculation for this tracer pair
                if verbose: print('Calculating power:', power_name)
                if iu <= iv:
                    for ik, _Pk_lin in enumerate(Pk_lin): # Loop over wavenumbers

                        # Two-halo term, treat non-linear halo bias carefully
                        if not simple_twohalo:
                            if beta is None: 
                                Pk_2h[ik] = self._Pk_2h(_Pk_lin, M, nu, profile_u.Wk[ik, :], profile_v.Wk[ik, :],
                                                        profile_u.mass_tracer, profile_v.mass_tracer, A)
                            else:
                                Pk_2h[ik] = self._Pk_2h(_Pk_lin, M, nu, profile_u.Wk[ik, :], profile_v.Wk[ik, :],
                                                        profile_u.mass_tracer, profile_v.mass_tracer, A, beta=beta[ik, :, :])

                        # One-halo term, treat discrete auto case carefully
                        if name_u == name_v: 
                            if correct_discrete and profile_u.discrete_tracer: # Treat discrete tracers
                                Wfac = profile_u.amplitude*(profile_u.amplitude-1.) # <N(N-1)> for discrete tracers
                            else:
                                Wfac = profile_u.amplitude**2 # <N^2> for others
                            if profile_u.variance is not None: Wfac += profile_u.variance # Add variance
                            Wprod = Wfac*(profile_u.Uk[ik, :]/profile_u.normalisation)**2 # Multiply by factors of normalisataion and profile
                        else:
                            Wprod = profile_u.Wk[ik, :]*profile_v.Wk[ik, :]
                        Pk_1h[ik] = self._Pk_1h(M, nu, Wprod)

                    # Shot noise corrections
                    # If '(not discrete) and shot' or 'discrete and (not shot)' no need to do anything as shot noise already correct
                    if (name_u == name_v) and profile_u.discrete_tracer:
                        if correct_discrete and (not subtract_shotnoise):
                            Pk_1h += Pk_SN[name_u] # Need to add shot noise
                        elif (not correct_discrete) and subtract_shotnoise:
                            warnings.warn('Warning: Subtracting shot noise while not treating discreteness properly is bad', RuntimeWarning)
                            Pk_1h[:] -= Pk_SN[name_u] # Need to subtract shot noise

                    # Suppress one-halo term
                    if k_trunc is not None: Pk_1h *= 1.-np.exp(-(k/k_trunc)**2)

                    # Finish
                    Pk_2h_dict[power_name], Pk_1h_dict[power_name] = Pk_2h.copy(), Pk_1h.copy()
                    Pk_hm_dict[power_name] = Pk_2h_dict[power_name]+Pk_1h_dict[power_name]

                else:
                    # No need to do these calculations twice
                    Pk_2h_dict[power_name] = Pk_2h_dict[reverse_name]
                    Pk_1h_dict[power_name] = Pk_1h_dict[reverse_name]
                    Pk_hm_dict[power_name] = Pk_hm_dict[reverse_name]

        # Finish
        if verbose: 
            t_end = time()
            print('Halomodel calculation time [s]:', t_end-t_start, '\n')
        return Pk_2h_dict, Pk_1h_dict, Pk_hm_dict


    def _Pk_2h(self, Pk_lin:float, M:np.ndarray, nu:np.ndarray, Wu:float, Wv:float,
               mass_u:bool, mass_v:bool, A:float, beta=None) -> float:
        '''
        Two-halo term at a specific wavenumber
        '''
        I_NL = 0. if beta is None else self._I_beta(beta, M, nu, Wu, Wv, mass_u, mass_v, A)
        Iu = self._I_2h(M, nu, Wu, mass_u, A)
        Iv = self._I_2h(M, nu, Wv, mass_v, A)
        return (Iu*Iv+I_NL)*Pk_lin


    def _Pk_1h(self, M:np.ndarray, nu:np.ndarray, WuWv:float) -> float:
        '''
        One-halo term at a specific wavenumber
        '''
        integrand = WuWv*self._mass_function_nu(nu)/M
        P_1h = halo_integration(integrand, nu)
        P_1h = P_1h*self.rhom
        return P_1h


    def _I_2h(self, M:np.ndarray, nu:np.ndarray, W:float, mass:bool, A:float) -> float:
        '''
        Evaluate the integral that appears in the two-halo term
        '''
        integrand = W*self._linear_bias_nu(nu)*self._mass_function_nu(nu)/M
        I_2h = halo_integration(integrand, nu)
        if mass: I_2h += A*W[0]/M[0]
        I_2h = I_2h*self.rhom
        return I_2h


    def _I_beta(self, beta:np.ndarray, M:np.ndarray, nu:np.ndarray, Wu:float, Wv:float, 
                massu:bool, massv:bool, A:float) -> float:
        '''
        Evaluates the beta_NL double integral
        '''
        from numpy import trapz
        integrand = np.zeros((len(nu), len(nu)))
        W1W2 = np.outer(Wu, Wv)
        g1g2 = np.outer(self._mass_function_nu(nu), self._mass_function_nu(nu))
        b1b2 =  np.outer(self._linear_bias_nu(nu), self._linear_bias_nu(nu))
        M1M2 = np.outer(M, M)
        integrand = beta*W1W2*g1g2*b1b2/M1M2
        integral = util.trapz2d(integrand, nu, nu)
        if do_I11 and massu and massv:
            integral += beta[0, 0]*(A**2)*Wu[0]*Wv[0]/M[0]**2
        if do_I12_I21 and massu:
            g = self._mass_function_nu(nu)
            b = self._linear_bias_nu(nu)
            integrand = beta[0, :]*Wv*g*b/M
            integral += (A*Wu[0]/M[0])*trapz(integrand, nu)
        if do_I12_I21 and massv:
            g = self._mass_function_nu(nu)
            b = self._linear_bias_nu(nu)
            integrand = beta[:, 0]*Wu*g*b/M
            integral += (A*Wv[0]/M[0])*trapz(integrand, nu)
        return integral*self.rhom**2


    def cross_halo_spectrum(self, k:np.ndarray, Pk_lin:np.ndarray, M:np.ndarray, sigmaM:np.ndarray, 
                            profiles:dict, M_halo:float, beta=None, simple_twohalo=False, k_trunc=None, verbose=False) -> tuple:
        '''
        Computes the power spectrum of a single tracer crossed with haloes of a single specific mass
        Args:
            k: Comoving wavenumbers [h/Mpc]
            Pk_lin(k): Linear power at each wavenumber [(Mpc/h)^3]
            M: Halo masses [Msun/h]
            sigmaM(M): Standard deviation of density field at scale corresponding to halo mass M
            profiles: Dictionary of halo profiles (halo_profile class) with associated field names
            M_halo: Halo mass at which to evaluatae cross spectra [Msun/h]
            beta(k, M): Optional array of beta_NL values at points M, k
            simple_twohalo: Should the scale-dependence of the two-halo term be ignored?
            k_trunc: None or wavenumber [h/Mpc] at which to truncate the one-halo term at large scales
            verbose: verbosity
        '''
        from time import time
        from scipy.interpolate import interp1d
        if verbose: t_start = time() # Initial time

        # Checks
        if simple_twohalo and (beta is not None): raise ValueError('A simple two-halo term is not compatible with non-linear halo bias')
        if not util.is_array_monotonic(M): raise ValueError('Halo mass array must be increasing monotonically')
        if not isinstance(profiles, dict): raise TypeError('profiles must be a dictionary')
        for profile in profiles.values():
            if (k != profile.k).all(): raise ValueError('k arrays must all be identical to those in profiles')
            if (M != profile.M).all(): raise ValueError('Mass arrays must be identical to those in profiles')

        # Create arrays of nu values that correspond to the halo mass
        nu = self._peak_height(M, sigmaM) # TODO: Raise error if nu[0] isn't << 1? or nu[-1] isn't >> 1?

        # Useful information
        if verbose:
            print('Redshift:', self.z)
            print('Halo mass range [log10(Msun/h)]:', np.log10(M[0]), np.log10(M[-1]))
            print('Peak height range:', nu[0], nu[-1])
            print('Number of integration points:', len(nu))

        # Calculate the missing halo-bias from the low-mass part of the integral
        integrand = self._mass_function_nu(nu)*self._linear_bias_nu(nu)
        A = 1.-halo_integration(integrand, nu)
        if verbose: print('Missing halo-bias-mass from two-halo integrand:', A)

        # Calculate nu(Mh) and W(Mh, k) by interpolating the input arrays
        # NOTE: Wk_halo_mass is not the halo profile, but the profile of the field evaluated at the halo mass!
        nu_M_interp = interp1d(np.log(M), nu, kind='cubic')
        nu_halo = nu_M_interp(np.log(M_halo))
        Wk_halo_mass = {}
        for name, profile in profiles.items():
            Wk = np.empty_like(profile.Wk[:, 0])
            for ik, _ in enumerate(k):
                WM_interp = interp1d(np.log(M), profile.Wk[ik, :], kind='cubic')
                Wk[ik] = WM_interp(np.log(M_halo))
            Wk_halo_mass[name] = Wk.copy()

        # Combine everything and return
        Pk_2h_dict, Pk_1h_dict, Pk_hm_dict = {}, {}, {}
        Pk_2h, Pk_1h = np.zeros_like(k), np.zeros_like(k)
        for name, profile in profiles.items():

            # Two-halo term if scale-dependence ignored
            if simple_twohalo:
                Pk_2h = self._Pk_2h_hu(Pk_lin, M, nu_halo, nu, profile.amplitude/profile.normalisation, profile.mass_tracer, A)

            # Loop over wavenumbers
            for ik, _Pk_lin in enumerate(Pk_lin):
                if not simple_twohalo:
                    if beta is None:
                        Pk_2h[ik] = self._Pk_2h_hu(_Pk_lin, M, nu_halo, nu, profile.Wk[ik, :], profile.mass_tracer, A)
                    else:
                        Pk_2h[ik] = self._Pk_2h_hu(_Pk_lin, M, nu_halo, nu, profile.Wk[ik, :], profile.mass_tracer, A, beta[ik, :])
                Pk_1h[ik] = Wk_halo_mass[name][ik] # Simply the halo profile at M=Mh here
            
            # Suppress one-halo term
            if k_trunc is not None: Pk_1h *= 1.-np.exp(-(k/k_trunc)**2)

            # Finish
            Pk_2h_dict[name], Pk_1h_dict[name] = Pk_2h.copy(), Pk_1h.copy()
            Pk_hm_dict[name] = Pk_2h_dict[name]+Pk_1h_dict[name]

        # Finalise
        if verbose: 
            t_end = time()
            print('Halomodel calculation time [s]:', t_end-t_start)
            print()
        return Pk_2h_dict, Pk_1h_dict, Pk_hm_dict


    def _Pk_2h_hu(self, Pk_lin:float, M:np.ndarray, nuh:float, nu:np.ndarray, 
                  Wk:float, mass:bool, A:float, beta=None) -> float:
        '''
        Two-halo term for halo-u at a specific wavenumber
        '''
        I_NL = 0. if beta is None else self._I_beta_hu(beta, M, nuh, nu, Wk, mass, A)
        Ih = self._linear_bias_nu(nuh) # Simply the linear bias
        Iu = self._I_2h(M, nu, Wk, mass, A) # Same as for the standard two-halo term
        return (Ih*Iu+I_NL)*Pk_lin


    def _I_beta_hu(self, beta:np.ndarray, M:np.ndarray, nu_halo:float, nu:np.ndarray, 
                   Wk:np.ndarray, mass:bool, A:float) -> float:
        '''
        Evaluates the beta_NL integral for halo-u
        '''
        from numpy import trapz
        b_halo = self._linear_bias_nu(nu_halo)
        g = self._mass_function_nu(nu)
        b = self._linear_bias_nu(nu)
        integrand = beta*Wk*g*b/M
        integral = trapz(integrand, nu)
        if mass: integral += A*beta[0]*Wk[0]/M[0]
        return b_halo*integral*self.rhom


    def _peak_height(self, M:np.ndarray, sigmaM:np.ndarray) -> np.ndarray:
        '''
        Calculate peak-height (nu) values from array of halo masses
        '''
        nu = self.dc/sigmaM
        return nu


    def virial_radius(self, M:np.ndarray) -> np.ndarray:
        '''
        Halo virial radius based on the halo mass and overdensity condition
        Args:
            M: Halo masses [Msun/h]
        '''
        return self.Lagrangian_radius(M)/np.cbrt(self.Dv)



    def bispectrum(self, k, Pk_lin, M, sigmaM, profiles, fastCalc=True, verbose=False) -> tuple:
        from time import time
        if verbose: t_start=time()

        # Checks
        if not len(k[0])==3: raise ValueError('k array must have 3 columns')
        if not len(Pk_lin[0])==len(k): raise ValueError(f'Pk_lin needs to have same length as k. Currently: Pk_lin has length {len(Pk_lin[0])} and k has {len(k[0])}')
        if not len(profiles)==3: raise ValueError('Need to have 3 profiles')
        if not util.is_array_monotonic(M): raise ValueError('Halo mass array must be increasing monotonically')
        for i, profile in enumerate(profiles):
            if profile.discrete_tracer:
                raise NotImplementedError('Bispectrum is only implemented for mass tracer')
            if (k[:,i] != profile.k).all(): raise ValueError('k arrays must all be identical to those in profiles')
            if (M != profile.M).all(): raise ValueError('Mass arrays must be identical to those in profiles')

        power_name='m-m-m'

        
        # Create arrays of nu values that correspond to the halo mass
        nu = self._peak_height(M, sigmaM) # TODO: Raise error if nu[0] isn't << 1? or nu[-1] isn't >> 1?

        # Useful information
        if verbose:
            print('Redshift:', self.z)
            print('Halo mass range [log10(Msun/h)]:', np.log10(M[0]), np.log10(M[-1]))
            print('Peak height range:', nu[0], nu[-1])
            print('Number of integration points:', len(nu))


        # Calculate the missing halo-bias from the low-mass part of the integral
        A = 1.-integrate.quad(lambda nu: self._mass_function_nu(nu)*self._linear_bias_nu(nu), nu[0], np.inf)[0]
        if verbose: print('Missing halo-bias-mass from the low-mass end of the two-halo integrand:', A)
        if A < 0.:  warnings.warn('Warning: Mass function/bias correction is negative!', RuntimeWarning)

        # Fill array for results
        Nks=len(k)
        Bi_3h_dict, Bi_2h_dict, Bi_1h_dict, Bi_hm_dict = {}, {}, {}, {}
        Bi_3h, Bi_2h, Bi_1h = np.zeros(Nks), np.zeros(Nks), np.zeros(Nks)

        # Loop over ks
        for i in range(Nks):
            k1=k[i, 0]
            k2=k[i, 1]
            k3=k[i, 2]

            Plin1=Pk_lin[0][i]
            Plin2=Pk_lin[1][i]
            Plin3=Pk_lin[2][i]

            Blin=self._bispec_tree(k1, k2, k3, Plin1, Plin2, Plin3)

            Bi_1h[i]=self._Bi_1h(M, nu, profiles[0].Wk[i, :], profiles[1].Wk[i, :], profiles[2].Wk[i, :])
            Bi_2h[i]=self._Bi_2h(M, nu, Plin1, Plin2, Plin3, 
                                                 profiles[0].Wk[i, :], 
                                                 profiles[1].Wk[i, :], 
                                                 profiles[2].Wk[i, :], 
                                                 A, fastCalc)
            Bi_3h[i]=self._Bi_3h(M, nu, Blin, profiles[0].Wk[i, :], 
                                                 profiles[1].Wk[i, :], profiles[2].Wk[i, :], A, fastCalc)
            

            # Finish
            Bi_3h_dict[power_name], Bi_2h_dict[power_name], Bi_1h_dict[power_name] = Bi_3h.copy(), Bi_2h.copy(), Bi_1h.copy()
            Bi_hm_dict[power_name] = Bi_3h_dict[power_name]+Bi_2h_dict[power_name]+Bi_1h_dict[power_name]                            

        # Finish
        if verbose:
            t_end=time()
            print("Bispectrum calculation time [s]:", t_end-t_start, '\n')

        return Bi_3h_dict, Bi_2h_dict, Bi_1h_dict, Bi_hm_dict


    def _Bi_1h(self, M:np.ndarray, nu:np.ndarray, W1:float, W2:float, W3:float):
        """One halo term of Bispectrum at specific wavenumber

        Args:
            M (np.ndarray): Halo mass [Msun/h]
            nu (np.ndarray): Dimensionless density parameter for HMF
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile

        Returns:
            float: one-halo term of bispectrum
        """
        integrand=W1*W2*W3*self._mass_function_nu(nu)/M
        Bi_1h=halo_integration(integrand, nu)
        Bi_1h = Bi_1h*self.rhom
        return Bi_1h

    def _Bi_2h(self, M:np.ndarray, nu:np.ndarray, Pk_lin1:float, Pk_lin2:float, Pk_lin3:float, W1:float, W2:float, W3:float, A:float, fastCalc:bool):
        """Two halo term of Bispectrum at specific wavenumber

        Args:
            M (np.ndarray): Halo mass [Msun/h]
            nu (np.ndarray): Dimensionless density parameter for HMF
            Pk_lin1 (float): Linear power at k1
            Pk_lin2 (float): Linear power at k2
            Pk_lin3 (float): Linear power at k3
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            A (float): Correction for mass integral at low masses
            fastCalc (bool): Whether approximation for 2-halo term should be used to speed up calculations

        Returns:
            float: two halo term of bispectrum
        """
        if fastCalc:
            Bi_2h=self._I21(M,  nu, W2, W3, A)*Pk_lin1
            Bi_2h+=self._I21(M,  nu, W1, W3, A)*Pk_lin2
            Bi_2h+=self._I21(M,  nu, W1, W2, A)*Pk_lin3
        else:

            Bi_2h=self._I11(M, nu, W1, A)*self._I21(M,  nu, W2, W3, A)*Pk_lin1
            Bi_2h+=self._I11(M, nu, W2, A)*self._I21(M,  nu, W1, W3, A)*Pk_lin2
            Bi_2h+=self._I11(M, nu, W3, A)*self._I21(M,  nu, W1, W2, A)*Pk_lin3

        return Bi_2h
    
    def _Bi_3h(self, M:np.ndarray, nu:np.ndarray, Bk_lin:float, W1:float, W2:float, W3:float, A:float, fastCalc:bool):
        """Three halo term of Bispectrum at specific wavenumber

        Args:
            M (np.ndarray): Halo mass [Msun/h]
            nu (np.ndarray): Dimensionless density parameter for HMF
            Bk_lin (float): Linear bispectrum at k1,k2,k3
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            A (float): Correction for mass integral at low masses

        Returns:
            float: three halo term of bispectrum
        """
        if fastCalc:
            Bi_3h=Bk_lin
        else:
            Bi_3h=self._I11(M, nu, W1, A)*self._I11(M, nu, W2, A)*self._I11(M, nu, W3, A)*Bk_lin

        return Bi_3h
    
    def _I11(self, M:np.ndarray, nu:np.ndarray, W:float, A):
        """ Halomodelintegral I_1^1 (1 halo profile + linear bias)

        Args:
            M (np.ndarray): Halo mass [Msun/h]
            nu (np.ndarray): Dimensionless density parameter for HMF
            W (float): Value of halo profile
            A (_type_): Correction for mass integral at low masses

        Returns:
            float: Value of I_1^1
        """
        integrand=W*self._linear_bias_nu(nu)*self._mass_function_nu(nu)/M
        I11=halo_integration(integrand, nu)
        I11+=A*W[0]/M[0]
        I11 = I11*self.rhom
        return I11
    

    def _I21(self, M:np.ndarray, nu:np.ndarray, W1:float, W2:float, A:float):
        """ Halomodelintegral I_2^1 (2 halo profiles + linear bias)

        Args:
            M (np.ndarray): Halo mass [Msun/h]
            nu (np.ndarray): Dimensionless density parameter for HMF
            W1 (float): Value of first halo profile
            W1 (float): Value of second halo profile
            A (_type_): Correction for mass integral at low masses

        Returns:
            float: Value of I_2^1
        """
        
        integrand=W1*W2*self._linear_bias_nu(nu)*self._mass_function_nu(nu)/M
        I21=halo_integration(integrand, nu)
        I21+=A*W1[0]*W2[0]/M[0]
        I21 = I21*self.rhom
        return I21


    def _bispec_tree(self, k1:float, k2:float, k3:float, Plin1: float, Plin2: float, Plin3: float):
        """ Treelevel Bispectrum

        Args:
            k1 (float): first wavenumber [h/Mpc]
            k2 (float): second wavenumber [h/Mpc]
            k3 (float): third wavenumber [h/Mpc]
            Plin1 (float): linear power at k1
            Plin2 (float): linear power at k2
            Plin3 (float): linear power at k3

        Returns:
            float: Treelevel Bispectrum at k1, k2, k3
        """
        bispec_tree=0

        bispec_tree+=Plin1*Plin2*self._F2(k1, k2, k3)
        
        bispec_tree+=Plin1*Plin3*self._F2(k1, k3, k2)

        bispec_tree+=Plin2*Plin3*self._F2(k2,k3,k1)
        
        return 2*bispec_tree
    
    def _F2(self, k1:float, k2:float, k3:float):
        """ Coupling kernel for tree-level bispectrum
        """
        if (k1==0) | (k2==0):
            return 0
        costheta12 = 0.5 * (k3 * k3 - k1 * k1 - k2 * k2) / (k1 * k2) #angle between \vec{k1} and \vec{k2}
        return (5. / 7.) + 0.5 * costheta12 * (k1 / k2 + k2 / k1) + (2. / 7.) * costheta12 * costheta12


    def trispectrum(self, k, Pk_lin, M, sigmaM, profiles, fastCalc=False, verbose=False) -> tuple:
        """Calculates Trispectrum

        Args:
            k (np.array): k-array. Needs to have 10 columns sorted by k1, k2, k3, k4, k12, k13, k14, k23, k24, k34 where kij=|ki+kj| [h/Mpc]
            Pk_lin (np.array): Linear powerspectrum of the ks. Needs to have 10 columns
            M (np.array): Halo masses [Msun/h]
            sigmaM (np.array): standard deviation of density at halo mass
            profiles (list): list of halo profiles. Needs to have 4 entries 
            fastCalc (bool, optional): Whether calculation should be sped-up, by setting I_11=1. !THIS HAS NOT BEEN TESTED!. Defaults to False.
            verbose (bool, optional): Control output. Defaults to False.

        Returns:
            tuple of dicts: 4-haloterm, 3-haloterm, 2-haloterm, 1-haloterm, Total
        """

        from time import time
        if verbose: t_start=time()

        # Checks
        if not len(k[0])==10: raise ValueError('k array must have 9 columns')
        if not len(Pk_lin[0])==len(k): raise ValueError(f'Pk_lin needs to have same length as k. Currently: Pk_lin has length {len(Pk_lin[0])} and k has {len(k[0])}')
        if not len(profiles)==4: raise ValueError('Need to have 4 profiles')
        if not util.is_array_monotonic(M): raise ValueError('Halo mass array must be increasing monotonically')
        for i, profile in enumerate(profiles):
            if profile.discrete_tracer:
                raise ValueError('Trispectrum is only implemented for mass tracer')
            if (k[:,i] != profile.k).all(): raise ValueError('k arrays must all be identical to those in profiles')
            if (M != profile.M).all(): raise ValueError('Mass arrays must be identical to those in profiles')

        power_name='m-m-m-m'

        # Create arrays of nu values that correspond to the halo mass
        nu = self._peak_height(M, sigmaM) # TODO: Raise error if nu[0] isn't << 1? or nu[-1] isn't >> 1?

        # Useful information
        if verbose:
            print('Redshift:', self.z)
            print('Halo mass range [log10(Msun/h)]:', np.log10(M[0]), np.log10(M[-1]))
            print('Peak height range:', nu[0], nu[-1])
            print('Number of integration points:', len(nu))


        # Calculate the missing halo-bias from the low-mass part of the integral
        A = 1.-integrate.quad(lambda nu: self._mass_function_nu(nu)*self._linear_bias_nu(nu), nu[0], np.inf)[0]
        if verbose: print('Missing halo-bias-mass from the low-mass end of the two-halo integrand:', A)
        if A < 0.:  warnings.warn('Warning: Mass function/bias correction is negative!', RuntimeWarning)

        # Fill array for results
        Nks=len(k)
        Tri_4h_dict, Tri_3h_dict, Tri_2h_dict, Tri_1h_dict, Tri_hm_dict = {}, {}, {}, {}, {}
        Tri_4h, Tri_3h, Tri_2h, Tri_1h = np.zeros(Nks), np.zeros(Nks), np.zeros(Nks), np.zeros(Nks)        

        # Loop over ks
        for i in range(Nks):
            Tk_lin=self._trispec_tree(k[i], Pk_lin[:,i])

            Tri_1h[i]=self._Tri_1h(M, nu, profiles[0].Wk[i, :], 
                                   profiles[1].Wk[i, :], profiles[2].Wk[i, :],
                                   profiles[3].Wk[i, :])



            Tri_2h[i]=self._Tri_2h(M, nu, Pk_lin[:,i], 
                                                 profiles[0].Wk[i, :], 
                                                 profiles[1].Wk[i, :], 
                                                 profiles[2].Wk[i, :], 
                                                 profiles[3].Wk[i, :],
                                                 A, fastCalc)
            Tri_3h[i]=self._Tri_3h(M, nu, k[i], Pk_lin[:,i],
                                   profiles[0].Wk[i,:],
                                   profiles[1].Wk[i,:],
                                   profiles[2].Wk[i,:],
                                   profiles[3].Wk[i,:],
                                   A, fastCalc)

            Tri_4h[i]=self._Tri_4h(M, nu, Tk_lin,
                                   profiles[0].Wk[i,:],
                                   profiles[1].Wk[i,:],
                                   profiles[2].Wk[i,:],
                                   profiles[3].Wk[i,:],
                                   A, fastCalc) 
            

            # Finish
            Tri_4h_dict[power_name], Tri_3h_dict[power_name], Tri_2h_dict[power_name], Tri_1h_dict[power_name] = Tri_4h.copy(), Tri_3h.copy(), Tri_2h.copy(), Tri_1h.copy()

            Tri_hm_dict[power_name] = Tri_4h_dict[power_name]+Tri_3h_dict[power_name]+Tri_2h_dict[power_name]+Tri_1h_dict[power_name]                            

        # Finish
        if verbose:
            t_end=time()
            print("Bispectrum calculation time [s]:", t_end-t_start, '\n')

        return Tri_4h_dict, Tri_3h_dict, Tri_2h_dict, Tri_1h_dict, Tri_hm_dict


    def _Tri_1h(self, M:np.ndarray, nu:np.ndarray, W1:float, W2:float, W3:float, W4:float):
        """1-halo term of trispectrum

        Args:
            M (np.ndarray): Halo masses [Msun/h]
            nu (np.ndarray): Dimensionless density parameter nu
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            W4 (float): Value of fourth halo profile

        """
        integrand=W1*W2*W3*W4*self._mass_function_nu(nu)/M
        Tri_1h=halo_integration(integrand, nu)
        Tri_1h=Tri_1h*self.rhom
        return Tri_1h
    
    def _Tri_2h(self, M:np.ndarray, nu:np.ndarray, Pk_lin:np.ndarray,
                W1:float, W2:float, W3:float, W4:float, A:float, fastCalc:bool ):
        """2-halo term of trispectrum

        Args:
            M (np.ndarray): Halo masses [Msun/h]
            nu (np.ndarray): Dimensionless density parameter nu
            Pk_lin (np.ndarray): Array of linear matter power spectrum (length: 10)
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            W4 (float): Value of fourth halo profile
            A (float): Mass integral correction
            fastCalc (bool): Whether I_11=1 should be assumed
        """
        P1=Pk_lin[0]
        P2=Pk_lin[1]
        P3=Pk_lin[2]
        P4=Pk_lin[3]
        P12=Pk_lin[4]
        P13=Pk_lin[5]
        P14=Pk_lin[6]

        if fastCalc:
            Tri_2h=P1*self._I31(M, nu, W2, W3, W4, A)
            Tri_2h+=P2*self._I31(M, nu, W1, W3, W4, A)
            Tri_2h+=P3*self._I31(M, nu, W1, W2, W4, A)
            Tri_2h+=P4*self._I31(M, nu, W1, W2, W3, A)

            Tri_2h+=P12*self._I21(M, nu, W1, W2, A)*self._I21(M, nu, W3, W4, A)
            Tri_2h+=P13*self._I21(M, nu, W1, W3, A)*self._I21(M, nu, W2, W4, A)
            Tri_2h+=P14*self._I21(M, nu, W1, W4, A)*self._I21(M, nu, W2, W3, A)
        else:
            Tri_2h=P1*self._I11(M, nu, W1, A)*self._I31(M, nu, W2, W3, W4, A)
            Tri_2h+=P2*self._I11(M, nu, W2, A)*self._I31(M, nu, W3, W4, W1, A)
            Tri_2h+=P3*self._I11(M, nu, W3, A)*self._I31(M, nu, W4, W1, W2, A)
            Tri_2h+=P4*self._I11(M, nu, W4, A)*self._I31(M, nu, W1, W2, W3, A)

            Tri_2h+=P12*self._I21(M, nu, W1, W2, A)*self._I21(M, nu, W3, W4, A)
            Tri_2h+=P13*self._I21(M, nu, W1, W3, A)*self._I21(M, nu, W2, W4, A)
            Tri_2h+=P14*self._I21(M, nu, W1, W4, A)*self._I21(M, nu, W2, W3, A)

        return Tri_2h

    def _Tri_3h(self, M:np.ndarray, nu:np.ndarray, k:np.ndarray, Pk_lin:np.ndarray,
                W1:float, W2:float, W3:float, W4:float, A:float, fastCalc:bool ):
        """3-halo term of trispectrum

        Args:
            M (np.ndarray): Halo masses [Msun/h]
            nu (np.ndarray): Dimensionless density parameter nu
            k (np.ndarray): Array of ks (length: 10)
            Pk_lin (np.ndarray): Array of linear matter power spectrum (length: 10)
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            W4 (float): Value of fourth halo profile
            A (float): Mass integral correction
            fastCalc (bool): Whether I_11=1 should be assumed
        """
        
        P1=Pk_lin[0]
        P2=Pk_lin[1]
        P3=Pk_lin[2]
        P4=Pk_lin[3]
        P12=Pk_lin[4]
        P13=Pk_lin[5]
        P14=Pk_lin[6]
        P23=Pk_lin[7]
        P24=Pk_lin[8]
        P34=Pk_lin[9]

        k1=k[0]
        k2=k[1]
        k3=k[2]
        k4=k[3]
        k12=k[4]
        k13=k[5]
        k14=k[6]
        k23=k[7]
        k24=k[8]
        k34=k[9]

        if fastCalc:
            Tri_3h=(self._I21(M, nu, W3, W4, A)*self._bispec_tree(k1, k2, k34, P1, P2, P34))
            Tri_3h+=(self._I21(M, nu, W1, W2, A)*self._bispec_tree(k3, k4, k12, P3, P4, P12))
            Tri_3h+=(self._I21(M, nu, W1, W3, A)*self._bispec_tree(k2, k4, k13, P2, P4, P13))
            Tri_3h+=(self._I21(M, nu, W1, W4, A)*self._bispec_tree(k2, k3, k14, P2, P3, P14))
            Tri_3h+=(self._I21(M, nu, W2, W3, A)*self._bispec_tree(k1, k4, k23, P1, P4, P23))
            Tri_3h+=(self._I21(M, nu, W2, W4, A)*self._bispec_tree(k1, k3, k24, P1, P3, P24))
        else:
            Tri_3h=(self._I11(M, nu, W1, A)*self._I11(M, nu, W2, A)*self._I21(M, nu, W3, W4, A)
                    *self._bispec_tree(k1, k2, k34, P1, P2, P34))
            Tri_3h+=(self._I11(M, nu, W3, A)*self._I11(M, nu, W4, A)*self._I21(M, nu, W1, W2, A)
                    *self._bispec_tree(k3, k4, k12, P3, P4, P12))
            Tri_3h+=(self._I11(M, nu, W2, A)*self._I11(M, nu, W4, A)*self._I21(M, nu, W1, W3, A)
                    *self._bispec_tree(k2, k4, k13, P2, P4, P13))
            Tri_3h+=(self._I11(M, nu, W2, A)*self._I11(M, nu, W3, A)*self._I21(M, nu, W1, W4, A)
                    *self._bispec_tree(k2, k3, k14, P2, P3, P14))
            Tri_3h+=(self._I11(M, nu, W1, A)*self._I11(M, nu, W4, A)*self._I21(M, nu, W2, W3, A)
                    *self._bispec_tree(k1, k4, k23, P1, P4, P23))
            Tri_3h+=(self._I11(M, nu, W1, A)*self._I11(M, nu, W3, A)*self._I21(M, nu, W2, W4, A)
                    *self._bispec_tree(k1, k3, k24, P1, P3, P24))
            
        return Tri_3h

    def _Tri_4h(self, M:np.ndarray, nu:np.ndarray, Tk_lin: float,
                W1: float, W2: float, W3: float, W4: float, A: float, fastCalc: bool):
        """4-halo term of trispectrum

        Args:
            M (np.ndarray): Halo masses [Msun/h]
            nu (np.ndarray): Dimensionless density parameter nu
            Tk_lin (np.ndarray): Treelevel trispectrum
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            W4 (float): Value of fourth halo profile
            A (float): Mass integral correction
            fastCalc (bool): Whether I_11=1 should be assumed
        """

        if fastCalc:
            Tri_4h=Tk_lin
        else:
            Tri_4h=(self._I11(M, nu, W1, A)*self._I11(M, nu, W2, A)*self._I11(M, nu, W3, A)
                    *self._I11(M, nu, W4, A)*Tk_lin)
        
        return Tri_4h
    
    def _trispec_tree(self, k:np.ndarray, Pk_lin:np.ndarray):
        """Treelevel trispectrum

        Args:
            k (np.ndarray): Array of ks (length: 10)
            Pk_lin (np.ndarray): Array of linear matter power spectrum (length: 10)
        """
        P1=Pk_lin[0]
        P2=Pk_lin[1]
        P3=Pk_lin[2]
        P4=Pk_lin[3]
        P12=Pk_lin[4]
        P13=Pk_lin[5]
        P14=Pk_lin[6]
        P23=Pk_lin[7]
        P24=Pk_lin[8]
        P34=Pk_lin[9]

        k1=k[0]
        k2=k[1]
        k3=k[2]
        k4=k[3]
        k12=k[4]
        k13=k[5]
        k14=k[6]
        k23=k[7]
        k24=k[8]
        k34=k[9]

        Ta=P1*P2*(P13*self._F2(k1, k13, k3)*self._F2(k2, k13, k4)
                  +P14*self._F2(k1, k14, k4)*self._F2(k2, k14, k3))
        Ta+=P1*P3*(P12*self._F2(k1, k12, k2)*self._F2(k3, k12, k4)
                   +P14*self._F2(k1, k14, k4)*self._F2(k3, k14, k2))
        Ta+=P1*P4*(P12*self._F2(k1, k12, k2)*self._F2(k4, k12, k3)
                   +P13*self._F2(k1, k13, k3)*self._F2(k4, k13, k2))
        Ta+=P2*P3*(P12*self._F2(k2, k12, k1)*self._F2(k3, k12, k4)
                   +P24*self._F2(k2, k24, k4)*self._F2(k3, k24,k1))
        Ta+=P2*P4*(P12*self._F2(k2, k12, k1)*self._F2(k4, k12,k3)
                   +P23*self._F2(k2, k23,k3)*self._F2(k4, k23, k1))
        Ta+=P3*P4*(P13*self._F2(k3, k13, k1)*self._F2(k4, k13, k2)
                   +P23*self._F2(k3, k23, k2)*self._F2(k4, k23, k1))
        

        Tb=P1*P2*P3*self._F3(k1, k2, k3, k4, k12, k13, k23)
        Tb+=P2*P3*P4*self._F3(k2, k3, k4, k1, k23, k24, k34)
        Tb+=P3*P4*P1*self._F3(k3, k4, k1, k2, k34, k13, k14)
        Tb+=P4*P1*P2*self._F3(k4, k1, k2, k3, k14, k24, k12)

        return 6*Tb+4*Ta
    
   
    def _I31(self, M:np.ndarray, nu:np.ndarray, W1:float, W2:float, W3:float, A:float):
        """I_31 kernel for trispectrum

        Args:
            M (np.ndarray): Halo masses [Msun/h]
            nu (np.ndarray): Dimensionless density parameter nu
            W1 (float): Value of first halo profile
            W2 (float): Value of second halo profile
            W3 (float): Value of third halo profile
            A (float): Halo mass integration correction

        """
        integrand = W1*W2*W3*self._linear_bias_nu(nu)*self._mass_function_nu(nu)/M
        I31=halo_integration(integrand, nu)
        I31+=A*W1[0]*W2[0]*W3[0]/M[0]
        I31=I31*self.rhom
        return I31
        
    def _F3(self, k1:float, k2:float, k3:float, k4:float, 
            k12:float, k13:float, k23:float):
        """F3 kernel

        Args: ks in h/Mpc
        """

        F3 = 7/54*(self._alpha(k1, k23, k4)*self._F2(k2, k3, k23)
                   +self._alpha(k2, k13, k4)*self._F2(k1, k3, k13)
                   +self._alpha(k3, k12, k4)*self._F2(k1, k2, k12))
        F3+= 4/54*(self._beta(k1, k23, k4)*self._G2(k2, k3, k23)
                   +self._beta(k2, k13, k4)*self._G2(k1, k3, k13)
                   +self._beta(k3, k12, k4)*self._G2(k1, k2, k12))
        F3+= 7/54*(self._alpha(k12, k3, k4)*self._G2(k1, k2, k12)
                   +self._alpha(k13, k2, k4)*self._G2(k1, k3, k13)
                   +self._alpha(k23, k1, k4)*self._G2(k2, k3, k23))
        
        return F3
    
    def _alpha(self, k1:float, k2:float, k3:float):
        """Helperfunction for treelevel trispectrum
        """
        if (k1==0) | (k2==0):
            return 0

        costheta12 = 0.5 * (k3 * k3 - k1 * k1 - k2 * k2) / (k1 * k2) #angle between \vec{k1} and \vec{k2}

        return 1+k2/k1*costheta12
    
    def _beta(self, k1:float, k2:float, k3:float):
        """Helperfunction for treelevel trispectrum
        """
        if (k1==0) | (k2==0):
            return 0
        costheta12 = 0.5 * (k3 * k3 - k1 * k1 - k2 * k2) / (k1 * k2) #angle between \vec{k1} and \vec{k2}

        return 0.5*(k1/k2 + k2/k1 + 2*costheta12)*costheta12
   
    def _G2(self, k1:float, k2:float, k3:float):
        """Helperfunction for treelevel trispectrum
        """
        if (k1==0) | (k2==0):
            return 0
        costheta12 = 0.5 * (k3 * k3 - k1 * k1 - k2 * k2) / (k1 * k2) #angle between \vec{k1} and \vec{k2}
        return (3. / 7.) + 0.5 * costheta12 * (k1 / k2 + k2 / k1) + (4. / 7.) * costheta12 * costheta12



### ###

### Beta_NL ###

def interpolate_beta_NL(k:np.ndarray, M:np.ndarray, M_small:np.ndarray, beta_NL_small:np.ndarray, 
                        scheme='RegularGridInterp', **kwargs) -> np.ndarray:
    '''
    Wrapper for various beta_NL interpolation schemes to go from coarse grid of halo masses
    to a finer grid of halo masses.
    Args:
        k: Comoving wavenumbers [h/Mpc]
        M: Desired halo masses [Msun/h]
        M_small: Current halo masses at which beta_NL_small is evaluated already
        beta_NL_small: Small beta_NL(k, M_small, M_small) array, which needs to be expanded
        scheme: Interpolation scheme
        **kwargs: To be passed to interpolation schemes
    '''
    if scheme == 'interp2d':
        beta_NL = _interpolate_beta_NL(k, M, M_small, beta_NL_small, **kwargs)
    elif scheme == 'RegularGridInterp':
        beta_NL = _RegularGridInterp_beta_NL(k, M_small, beta_NL_small, k, M, **kwargs)
    elif scheme == 'RegularGridInterp_log':
        beta_NL = _RegularGridInterp_beta_NL_log(k, M_small, beta_NL_small, k, M, **kwargs)
    else:
        raise ValueError('beta_NL interpolation method not recognised')
    return beta_NL


def _interpolate_beta_NL(k:np.ndarray, M:np.ndarray, M_small:np.ndarray, beta_NL_small:np.ndarray, 
                         fill_value=0.) -> np.ndarray:
    '''
    Interpolate beta_NL from a small grid to a large grid for halo-model calculations.
    TODO: Can I remove inefficient loops here?
    '''
    from scipy.interpolate import interp2d
    beta_NL = np.zeros((len(k), len(M), len(M))) # Array for output
    for ik, _ in enumerate(k):
        beta_NL_interp = interp2d(np.log(M_small), np.log(M_small), beta_NL_small[ik, :, :],
            kind='linear', fill_value=fill_value)
        for iM1, M1 in enumerate(M):
            for iM2, M2 in enumerate(M):
                beta_NL[ik, iM1, iM2] = beta_NL_interp(np.log(M1), np.log(M2))
    return beta_NL


def _RegularGridInterp_beta_NL(k_in:np.ndarray, M_in:np.ndarray, beta_NL_in:np.ndarray, 
                               k_out:np.ndarray, M_out:np.ndarray, method='linear') -> np.ndarray:
    '''
    Supported methods are 'linear', 'nearest', 'slinear', 'cubic', and 'quintic'
    '''
    from scipy.interpolate import RegularGridInterpolator
    bnl_interp = RegularGridInterpolator([np.log(k_in), M_in, M_in], beta_NL_in,
        method=method, fill_value=None, bounds_error=False)
    bnl_out = np.zeros((len(k_out), len(M_out), len(M_out)))
    indices = np.vstack(np.meshgrid(np.arange(k_out.size), np.arange(M_out.size), np.arange(M_out.size),
                                    copy=False)).reshape(3, -1).T
    values = np.vstack(np.meshgrid(np.log(k_out), M_out, M_out, 
                                   copy=False)).reshape(3, -1).T
    bnl_out[indices[:, 0], indices[:, 1], indices[:, 2]] = bnl_interp(values)
    return bnl_out


def _RegularGridInterp_beta_NL_log(k_in:np.ndarray, M_in:np.ndarray, beta_NL_in:np.ndarray, 
                                   k_out:np.ndarray, M_out:np.ndarray, method='linear') -> np.ndarray:
    '''
    Supported methods are 'linear', 'nearest', 'slinear', 'cubic', and 'quintic'
    '''
    from scipy.interpolate import RegularGridInterpolator
    bnl_interp = RegularGridInterpolator([np.log10(M_in), np.log10(M_in), np.log(k_in)], beta_NL_in,
        method=method, fill_value=None, bounds_error=False)
    bnl_out = np.zeros((len(k_out), len(M_out), len(M_out)))
    indices = np.vstack(np.meshgrid(np.arange(k_out.size), np.arange(M_out.size), np.arange(M_out.size), 
                                    copy=False)).reshape(3, -1).T
    values = np.vstack(np.meshgrid(np.log(k_out), np.log10(M_out), np.log10(M_out), 
                                   copy=False)).reshape(3, -1).T
    bnl_out[indices[:, 0], indices[:, 1], indices[:, 2]] = bnl_interp(values)
    return bnl_out

### ###

### Halo profiles ###

class profile():
    '''
    Class for halo profiles
    '''
    def __init__(self, k:np.ndarray, M:np.ndarray, Uk:np.ndarray, Wk:np.ndarray, 
                 amplitude=None, normalisation=1., variance=None, mass_tracer=False, discrete_tracer=False):
        self.k, self.M = k.copy(), M.copy()
        self.Uk, self.Wk = Uk.copy(), Wk.copy()
        self.amplitude = amplitude.copy() if amplitude is not None else None
        self.normalisation = normalisation
        self.variance = variance.copy() if variance is not None else None
        self.mass_tracer, self.discrete_tracer = mass_tracer, discrete_tracer

    def __str__(self):
        log_limit = 1e5
        print('Mass tracer:', self.mass_tracer)
        print('Discrete tracer:', self.discrete_tracer)
        if self.normalisation != 1.: print('Field normalisation:', self.normalisation)
        print('Number of wavenumber bins:', len(self.k))
        print('Number of mass bins:', len(self.M))
        print('Wavenumber range [log10(h/Mpc)]: %1.3f %1.3f'%(np.log10(self.k[0]), np.log10(self.k[-1])))
        print('Halo mass range [log10(Msun/h)]: %1.3f %1.3f'%(np.log10(self.M[0]), np.log10(self.M[-1])))
        print('The following are at the low and high halo mass ends')
        if self.amplitude[0] > log_limit:
            print('Profile amplitude mean [log10]:', np.log10(self.amplitude[0]), np.log10(self.amplitude[-1]))
        else:
            print('Profile amplitude mean:', self.amplitude[0], self.amplitude[-1])
        if self.variance is not None:
            if self.variance[0] > log_limit:
                print('Profile amplitude variance [log10]:', np.log10(self.variance[0]), np.log10(self.variance[-1]))
            else:
                print('Profile amplitude variance:', self.variance[0], self.variance[-1])
        print('Dimensionless profiles at low k (should be ~1):', self.Uk[0, 0], self.Uk[0, -1])
        print('Dimensionful profiles at low k (should be amplitudes):', self.Wk[0, 0], self.Wk[0, -1])
        return ''

    @classmethod
    def Fourier(cls, k:np.ndarray, M:np.ndarray, Uk:np.ndarray,
                amplitude=None, normalisation=1., variance=None, mass_tracer=False, discrete_tracer=False):
        '''
        Class initialisation for Fourier space halo profiles.
        Uk is assumed to be an array Uk(k, M) of the profile Fourier transform.
        If amplitude=None then Uk is assumed to be dimensionful, otherwise Uk is assumed dimensionless with Uk(k->0, M) = 1
        Matter profiles have amplitude=M (halo mass), galaxy profiles have amplitude=N (number of galaxies)
        Args:
            k: Comoving wavenumbers [h/Mpc]
            M: Halo masses [Msun/h] going from low to high
            Uk: Two-dimensional array of halo Fourier transform (order k, M)
            amplitude: Halo profile amplitudes at halo masses 'M' (e.g., M for mass; N for galaxies)
            normalisation: Field normalisation (e.g., rhom for mass, mean galaxy number density for galaxies)
            variance: Variance in the profile amplitude at each halo mass (e.g., N for Poisson galaxies)
            mass_tracer: Are contributions expected for M < M[0] (e.g., matter)?
            discrete_tracer: Does the profile correspond to that of a discrete tracer (e.g., galaxies)?
        '''
        # Set internal variables
        if Uk.shape != (k.shape[0], M.shape[0]): raise ValueError('k, M, array shapes do not match')
        if amplitude is None:
            amplitude = Uk[0, :] # TODO: Integrate to get this? This relies on k[0] being small!
            Wk = Uk.copy()
            _Uk = Uk/amplitude
        else:
            _Uk = Uk.copy()
            Wk = (amplitude*Uk)/normalisation
        profile = cls(k, M, _Uk, Wk, amplitude=amplitude, normalisation=normalisation, variance=variance, 
                      mass_tracer=mass_tracer, discrete_tracer=discrete_tracer)
        return profile

    @classmethod
    def configuration(cls, k:np.ndarray, M:np.ndarray, rv:np.ndarray, c:np.ndarray, differential_profile:callable,
                      amplitude=None, normalisation=1., variance=None, mass_tracer=False, discrete_tracer=False):
        ''''
        Alternative class initialisation for configuration-space haloes.
        differential_profile is a halo (density or whatever) profile multiplied by 4pi r^2.
        If amp=None then Prho is assumed to be normalised correctly, otherwise Phro can
        have any normalisation and will be renormalaised by amp to have the correct 'mass'.
        TODO: Are loops necessary here?
        Args:
            k: Comoving wavenumbers [h/Mpc] going from low to high
            M: Halo masses [Msun/h] going from low to high
            differential_profile: Function to evaluate halo profile as a function of radius: P(r, M, rv, c)
            rv: Comoving halo virial radii [Mpc/h]
            c: Halo concentration
            amp: Halo profile amplitudes at halo masses 'M' (e.g., M for mass; N for galaxies)
            norm: Float for field normalisation (e.g., rhom for mass, ng for galaxies)
            var: Var(N(M)) (auto)variance in the profile amplitude at each halo mass (e.g., N for Poisson galaxies)
            mass_tracer: Are contributions expected for M < M[0] (e.g., matter)?
            discrete_tracer: Does the profile correspond to that of a discrete tracer (e.g., galaxies)?
        '''
        _amplitude = np.zeros_like(M)
        Uk, Wk = np.zeros((len(k), len(M))), np.zeros((len(k), len(M)))
        for iM, (_M, _rv, _c) in enumerate(zip(M, rv, c)):
            _amplitude[iM] = _halo_window(0., _M, _rv, _c, differential_profile) # Amplitiude
        for ik, _k in enumerate(k):
            for iM, (_M, _rv, _c) in enumerate(zip(M, rv, c)):
                W = _halo_window(_k, _M, _rv, _c, differential_profile)
                if amplitude is None:
                    Wk[ik, iM] = W
                    Uk[ik, iM] = Wk[ik, iM]/_amplitude[iM] # Normalise
                else:
                    Uk[ik, iM] = W/_amplitude[iM]
                    Wk[ik, iM] = Uk[ik, iM]*amplitude[iM]
        if amplitude is not None: _amplitude = amplitude.copy()
        profile = cls.Fourier(k, M, Uk, amplitude=_amplitude, normalisation=normalisation, variance=variance, 
                              mass_tracer=mass_tracer, discrete_tracer=discrete_tracer)
        return profile

### Halo profiles in configuration space ###

def _halo_window(k:float, M:float, rv:float, c:float, diff_profile:callable) -> float:
    '''
    Compute the halo window function via integration given a differential 'density' profile P(r) = 4*pi*r^2*rho(r)
    TODO: This should almost certainly be done with a dedicated integration routine
    TODO: Can this be made to accept arrays of M, rv, c as arguments? This would avoid loops
    '''
    from scipy.special import spherical_jn

    if win_integration in [integrate.trapezoid, integrate.simps, integrate.romb]:
        R = np.linspace(0., rv, nr_win_integration)
        integrand = spherical_jn(0, k*R)*diff_profile(R, M, rv, c)
        if win_integration in [integrate.romb]: dR = R[1]-R[0]

    # Integration
    if win_integration in [integrate.trapezoid, integrate.simps]:
        Wk = win_integration(integrand, R)
    elif win_integration in [integrate.romb]:
        Wk = win_integration(integrand, dR)
    elif win_integration in [integrate.quad]:
        Wk, _ = win_integration(lambda r: spherical_jn(0, k*r)*diff_profile(r, M, rv, c), 0., rv, epsrel=eps_win_integration)
    elif win_integration in [integrate.quadrature]:
        Wk, _ = win_integration(lambda r: spherical_jn(0, k*r)*diff_profile(r, M, rv, c), 0., rv, rtol=eps_win_integration)
    elif win_integration in [integrate.romberg]:
        Wk = win_integration(lambda r: spherical_jn(0, k*r)*diff_profile(r, M, rv, c), 0., rv, rtol=eps_win_integration)
    else:
        raise ValueError('Halo window function integration method not recognised')
    return Wk


### Halo profiles in Fourier space ###

def window_function(k:np.ndarray, rv:np.ndarray, *args, profile=None) -> np.ndarray:
    '''
    Fourier transforms of halo profiles
    Args:
        k: Comoving wavenumbers [h/Mpc]
        rv: Comoving halo virial radii [Mpc/h]
        *args: Additional arguments for halo profiles (e.g., concentration)
        profile: Profile name: 
            'delta': delta function concentrated at halo centre
            'isothermal': 1/r^2
            'NFW': Navarro, Frenk & White (1997)
    '''
    if profile == 'delta':
        Wk = np.ones((len(k), len(rv)))
    elif profile == 'isothermal':
        Wk = _win_isothermal(k, rv)
    elif profile == 'NFW':
        Wk = _win_NFW(k, rv, *args)
    else:
        raise ValueError('Halo profile not recognised')
    return Wk


def _win_isothermal(k:np.ndarray, rv:np.ndarray) -> np.ndarray:
    '''
    Normalised Fourier transform for an isothermal profile
    '''
    from scipy.special import sici
    kv = np.outer(k, rv)
    Si, _ = sici(kv)
    Wk = Si/(kv)
    return Wk


def _win_NFW(k:np.ndarray, rv:np.ndarray, c:np.ndarray) -> np.ndarray:
    '''
    Normalised Fourier transform for an NFW profile
    '''
    from scipy.special import sici
    rs = rv/c
    kv = np.outer(k, rv)
    ks = np.outer(k, rs)
    Sisv, Cisv = sici(ks+kv)
    Sis, Cis = sici(ks)
    f1 = np.cos(ks)*(Cisv-Cis)
    f2 = np.sin(ks)*(Sisv-Sis)
    f3 = np.sin(kv)/(ks+kv)
    f4 = _NFW_factor(c)
    Wk = (f1+f2-f3)/f4
    return Wk


def _NFW_factor(c:np.ndarray) -> np.ndarray:
    '''
    Factor from normalisation that always appears in NFW equations
    '''
    return np.log(1.+c)-c/(1.+c)


def matter_profile(k:np.ndarray, M:np.ndarray, rv:np.ndarray, c:np.ndarray, Om_m:float) -> profile:
    '''
    Pre-configured matter NFW profile
    Args:
        k: Comoving wavenumbers [h/Mpc]
        M: Halo masses [Msun/h]
        rv: Comoving halo virial radii [Mpc/h]
        c: Halo concentrations
        Om_m: Cosmological matter density
    '''
    rhom = comoving_matter_density(Om_m)
    Uk = window_function(k, rv, c, profile='NFW')
    return profile.Fourier(k, M, Uk, amplitude=M, normalisation=rhom, mass_tracer=True)

### ###

### Halo concentration

def concentration(M:np.ndarray, z:float, method='Duffy et al. (2008)', halo_definition='M200') -> np.ndarray:
    '''
    Halo concentration as a function of halo mass and redshift
    Args:
        M: Halo masses [Msun/h]
        z: redshift
        method: Name of concentration-mass relataion
            Duffy et al. (2008)
        halo_definition: Halo overdensity definition
            M200: 200 times the mean background density
            Mvir: 'virial' density according to spherical-collapse
            M200c: 200 times the critical density
    '''
    if method == 'Duffy et al. (2008)':
        c = _concentration_Duffy(M, z, halo_definition)
    else:
        raise ValueError('Halo concentration not recognised')
    return c


def _concentration_Duffy(M:np.ndarray, z:float, halo_definition='M200') -> np.ndarray:
    '''
    Duffy et al (2008; 0804.2486) c(M) relation for WMAP5, See Table 1
    Appropriate for the full (rather than relaxed) samples
    '''
    M_piv = 2e12 # Pivot mass [Msun/h]
    if halo_definition in ['M200', '200', '200b']:
        A = 10.14; B = -0.081; C = -1.01
    elif halo_definition in ['vir', 'virial', 'Mvir']:
        A = 7.85; B = -0.081; C = -0.71
    elif halo_definition in ['M200c', '200c']:
        A = 5.71; B = -0.084; C = -0.47
    else:
        raise ValueError('Halo definition not recognised')
    return A*(M/M_piv)**B*(1.+z)**C # Equation (4) in 0804.2486

### ###

### Halo-occupation distribution (HOD) ###

def HOD_mean(M:np.ndarray, method='Zheng et al. (2005)', **kwargs) -> tuple:
    '''
    Returns the expected (mean) number of central and satellite galaxies as a tuple
    Halo occupation distribution (HOD)
    Args:
        M: Halo masses [Msun/h]
        method: Name of 
            'simple': Very basic HOD, see code
            'Zehavi et al. (2004)'
            'Zheng et al. (2005)'
            'Zhai et al. (2017)'
        **kwargs: For specific HOD
    '''
    if method == 'simple':
        result = _HOD_simple(M, **kwargs)
    elif method == 'Zehavi et al. (2004)':
        result = _HOD_Zehavi(M, **kwargs)
    elif method == 'Zheng et al. (2005)':
        result = _HOD_Zheng(M, **kwargs)
    elif method == 'Zhai et al. (2017)':
        result = _HOD_Zhai(M, **kwargs)
    else:
        raise ValueError('HOD method not recognised')
    return result


def _HOD_simple(M:np.ndarray, Mmin=1e12, Msat=1e13, alpha=1.) -> tuple:
    '''
    Simple HOD model
    '''
    Nc = np.heaviside(M-Mmin, 1.)
    Ns = Nc*(M/Msat)**alpha
    return Nc, Ns


def _HOD_Zehavi(M:np.ndarray, Mmin=1e12, M1=1e13, alpha=1.) -> tuple:
    '''
    HOD model from Zehavi et al. (2004; https://arxiv.org/abs/astro-ph/0703457)
    Same as Zheng model in the limit that sigma=0 and M0=0
    Mean number of central galaxies is only ever 0 or 1 in this HOD
    '''
    Nc = np.heaviside(M-Mmin, 1.)
    Ns = (M/M1)**alpha
    return Nc, Ns


def _HOD_Zheng(M:np.ndarray, Mmin=1e12, sigma=0.15, M0=1e12, M1=1e13, alpha=1.) -> tuple:
    '''
    Zheng et al. (2005; https://arxiv.org/abs/astro-ph/0408564) HOD model
    '''
    from scipy.special import erf
    if sigma == 0.:
        Nc = np.heaviside(M-Mmin, 1.)
    else:
        Nc = 0.5*(1.+erf(np.log10(M/Mmin)/sigma))
    Ns = (np.heaviside(M-M0, 1.)*(M-M0)/M1)**alpha
    return Nc, Ns


def _HOD_Zhai(M:np.ndarray, Mmin=10**13.68, sigma=0.82, Msat=10**14.87, alpha=0.41, Mcut=10**12.32) -> tuple:
    '''
    HOD model from Zhai et al. (2017; https://arxiv.org/abs/1607.05383)
    '''
    from scipy.special import erf
    if sigma == 0.:
        Nc = np.heaviside(M-Mmin, 1.)
    else:
        Nc = 0.5*(1.+erf(np.log10(M/Mmin)/sigma))
    Ns = ((M/Msat)**alpha)*np.exp(-Mcut/M) # Paper has a Nc(M) multiplication, but I think the central condition covers this
    return Nc, Ns


def HOD_variance(p:np.ndarray, lam:np.ndarray, central_condition=False) -> tuple:
    '''
    Expected variance (and covariance) in the numbers of central and satellite galaxies
    Assumes Bernoulli statistics for centrals and Poisson statistics for satellites
    The central condition modifies an 'underlying' Poisson distribution in a calculable way
    Args:
        p: Probability of halo hosting a central galaxy
        lam: Mean number of satellite galaxies (iff central_condition=False)
        central_condition: Does a central need to be present in order for there to be a satellite?
    '''
    vcc = p*(1.-p) # Bernoulli
    if central_condition:
        vss = p*lam*(1.+lam*(1.-p)) # Modified Poisson
        vcs = lam*(1.-p)            # Induced covariance
    else:
        vss = lam # Poisson
        vcs = 0.  # No covariance
    return vcc, vss, vcs

### ###