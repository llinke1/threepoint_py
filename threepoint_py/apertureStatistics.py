import numpy as np
import scipy.integrate as integrate

class apertureStatistics:
    def __init__(self, limber) -> None:
        self.limber=limber

    
    def uHat(self, eta):
        tmp=0.5*eta**2
        return tmp*np.exp(-tmp)
        
    def integrand_Map3(self, ell1, ell2, phi,
                       theta1, theta2, theta3,
                       tomo1, tomo2, tomo3):
        
        ell3=np.sqrt(ell1**2+ell2**2+2*ell1*ell2*np.cos(phi))

        bk=self.limber.bkappa(ell1, ell2, ell3, tomo1, tomo2, tomo3)

        return ell1*ell2*bk*self.uHat(ell1*theta1)*self.uHat(ell2*theta2)*self.uHat(ell3*theta3)
        
    def Map3(self, theta1, theta2, theta3, 
             tomo1=0, tomo2=0, tomo3=0):
        
        # Define the integration limits
        lMax=10./np.min([theta1, theta2, theta3])

        ell1_limits = [1, lMax]
        ell2_limits = [1, lMax]
        phi_limits = [0, 2 * np.pi]
        
        # Wrapper function to pass the additional parameters
        def integrand_wrapper(ell1, ell2, phi):
            return self.integrand_Map3(ell1, ell2, phi, theta1, theta2, theta3, tomo1, tomo2, tomo3)
        
        # Perform the integration
        result, error = integrate.nquad(integrand_wrapper, [ell1_limits, ell2_limits, phi_limits])
        
        # Prefactor
        prefactor=1./8/np.pi**3

        return result*prefactor