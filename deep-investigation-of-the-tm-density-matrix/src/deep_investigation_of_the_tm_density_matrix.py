# %% [markdown]
# # Time Molecule

# %% [markdown]
# Paper is here: https://iopscience.iop.org/article/10.1088/2058-9565/abffbc

# %%
# %pylab inline

# %%
def spines(ax=None):
    if ax is None:
        ax = plt.gca()
    dict(ax.spines.items())["left"].set_position(('outward', 10))
    dict(ax.spines.items())["bottom"].set_position(('outward', 10))
    dict(ax.spines.items())["top"].set_position(('outward', 10))
    dict(ax.spines.items())["right"].set_position(('outward', 10))
    
def annotate_distance(ax, text, point1, point2, linestyle, fontsize, textoffset = (0.1,0)):
    ax.annotate('', point1, point2, \
            arrowprops={'arrowstyle':'<->', 'linestyle':linestyle, "facecolor":"black"}, fontsize=fontsize);
    ax.annotate(text, point1, (0.5*(point1[0]+point2[0])+textoffset[0], 0.5*(point1[1]+point2[1])+textoffset[1]),
                fontsize=fontsize)

# %%
#mpl.style.use('classic')
#mpl.style.use('seaborn')
mpl.style.use('default')

# %%
from scipy import *
from scipy.constants import e, h, hbar
from qutip import *
from IPython.display import HTML
import matplotlib as mpl
import matplotlib.pyplot as plt
from numpy import *
import random
import scipy.linalg as la
from scipy.linalg import expm, sinm, cosm
import pandas
import numpy
from mpl_toolkits.mplot3d.axes3d import Axes3D
import numpy as np
import matplotlib

# %%
from ipywidgets import IntProgress
from IPython.display import display
import time

# %%
font = {"size":15}
matplotlib.rc("font", **font)

# %%


# %%
def PauliMatrix (n):
    if n == 0:
        return  [[1, 0], [0, 1]]
    if n == 1:
        return  [[0, 1], [1, 0]]
    if n == 2:
        return  [[0, -1j], [1j, 0]]
    if n == 3:
        return  [[1, 0], [0, -1]]
    if n == 4:
        return  [[1, 0], [0, 1]]
    return print ('WRONG Pauli Matrix ID')

# %%
def tensorize1SiteMatrixKroneker(nSites, nSite, nPauli):
    A = zeros(nSites - nSite) 
    B = zeros(nSite - 1)
    C = []
    for i in B:
        C.append(int(i))
    C.append(nPauli)
    for i in A:
        C.append(int(i)) 
    D = []    
    for i in C:
        D.append(PauliMatrix(i))   
    D1=D[0]
    for i in range(1, nSites,1):
        D1=kron(D1,D[i])
    return D1

def fixedLineKK(nSites, k):
    E = []
    for i in range(0, nSites - 1,1):
        E.append(np.dot(tensorize1SiteMatrixKroneker(nSites, i+1, k),tensorize1SiteMatrixKroneker(nSites, i+2, k)))
    return E

def fixedLocalK(nSites, k):
    F = []
    for i in range(0, nSites,1):
        F.append(tensorize1SiteMatrixKroneker(nSites, i+1, k))
    return F
def disorderedLocalK(nSites, k):
    G = []
    for i in range(0, nSites,1):
        G.append(random.random()*tensorize1SiteMatrixKroneker(nSites, i+1, k))
    return G
def deltaF (w, sitesN):
    H = []
    for i in range(0, sitesN,1):
        H.append(w*(random.random()*2-1))
    return H

def deltaS (w, sitesN):
    H = []
    H.append(0)
    for i in range(1, sitesN,1):
        H.append(i*w/(sitesN-1))
    return H

def deltaF3D (w, sitesN):
    H = []
    for j in range (0, size(w)-1,1):
        HH=[]
        for i in range(0, sitesN,1):
            HH.append(w[j]*(random.random()*2-1))
        H.append(HH)
    return H

def Ufunc(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, i, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) + \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 2),tensorize1SiteMatrixKroneker(nSites, 2, 2))            #interaction
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1)) + \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 2),tensorize1SiteMatrixKroneker(nSites, i+1, 2))
    
    return np.dot(expm(-1j*alpha*X),expm((-1j*T*(Z+g*xxyy)))) 

def Ufunc_all_to_all(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, i, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) - \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1))            #interaction
    for i in range(1, nSites+1,1):
        for j in range(1,nSites+1,1):
            if i<j:
                #print(i,j)
                xxyy = xxyy + np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, j, 1)) + \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 2),tensorize1SiteMatrixKroneker(nSites, j, 2))
    
    return np.dot(expm(-1j*alpha*X),expm((-1j*T*(Z+g*xxyy)))) 

def Ufunc_all_to_all_Ising(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, i, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 3),tensorize1SiteMatrixKroneker(nSites, 2, 3)) - \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 3),tensorize1SiteMatrixKroneker(nSites, 2, 3))            #interaction
    for i in range(1, nSites+1,1):
        for j in range(1,nSites+1,1):
            if i<j:
                xxyy = xxyy + np.dot(tensorize1SiteMatrixKroneker(nSites, i, 3),tensorize1SiteMatrixKroneker(nSites, j, 3))
    
    return np.dot(expm(-1j*alpha*X),expm((-1j*T*(Z+g*xxyy)))) 


def Ufunc_alpha(nSites,alpha,g,T,delta):
    X = alpha[0]*tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + alpha[i-1]*tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, i, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) + \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 2),tensorize1SiteMatrixKroneker(nSites, 2, 2))            #interaction
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1)) + \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 2),tensorize1SiteMatrixKroneker(nSites, i+1, 2))
    
    return np.dot(expm(-1j*X),expm((-1j*T*(Z+g*xxyy))))

def Gfunc(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, 1, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) + \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 2),tensorize1SiteMatrixKroneker(nSites, 2, 2))            #interaction
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1)) + \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 2),tensorize1SiteMatrixKroneker(nSites, i+1, 2))
    
    return np.dot(expm(-1j*0*X),expm((-1j*T*(Z+g*xxyy)))) 

def states(phiInitFull, Time):
    A = np.array([phiInitFull])
    for i in range(0, Time-1,1):
        A = np.append(A, [np.dot(U,A[i])], 0)
    return A

def states_crop(phiInitFull, Time, N):
    A = np.array([phiInitFull])
    for i in range(0, Time-2,1):
        A = np.append(A, [np.dot(U,A[i])], 0)
        G = Gfunc(nSites,alpha,g,T/N,delta)
    for i in range(1,N):
        A = np.append(A, [np.dot(G,A[-1])], 0)
    return A

def UfuncZZ(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, 1, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) + \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 2),tensorize1SiteMatrixKroneker(nSites, 2, 2)) - \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 3),tensorize1SiteMatrixKroneker(nSites, 2, 3)) #interaction
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1)) + \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 2),tensorize1SiteMatrixKroneker(nSites, i+1, 2)) - \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 3),tensorize1SiteMatrixKroneker(nSites, i+1, 3))
    
    return np.dot(expm(-1j*alpha*X),expm((-1j*T*(Z+g*xxyy)))) 

def GfuncZZ(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, 1, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) + \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 2),tensorize1SiteMatrixKroneker(nSites, 2, 2)) - \
           np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 3),tensorize1SiteMatrixKroneker(nSites, 2, 3))          #interaction
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1)) + \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 2),tensorize1SiteMatrixKroneker(nSites, i+1, 2)) - \
                    np.dot(tensorize1SiteMatrixKroneker(nSites, i, 3),tensorize1SiteMatrixKroneker(nSites, i+1, 3))
    
    return np.dot(expm(-1j*0*X),expm((-1j*T*(Z+g*xxyy)))) 

def states_cropZZ(phiInitFull, Time, N):
    A = np.array([phiInitFull])
    for i in range(0, Time-2,1):
        A = np.append(A, [np.dot(U,A[i])], 0)
        G = GfuncZZ(nSites,alpha,g,T/N,delta)
    for i in range(1,N):
        A = np.append(A, [np.dot(G,A[-1])], 0)
    return A

def UfuncXX(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, 1, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1))
           
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1))
                    
    
    return np.dot(expm(-1j*alpha*X),expm((-1j*T*(Z+g*xxyy)))) 

def GfuncXX(nSites,alpha,g,T,delta):
    X = tensorize1SiteMatrixKroneker(nSites, 1, 1)                        # spins rotation
    Z = delta[0]*tensorize1SiteMatrixKroneker(nSites, 1, 3)               # spins with disorder
    for i in range(2, nSites+1,1):
        X = X + tensorize1SiteMatrixKroneker(nSites, i, 1)
        Z = Z + delta[i-1]*tensorize1SiteMatrixKroneker(nSites, 1, 3)
    
    xxyy = np.dot(tensorize1SiteMatrixKroneker(nSites, 1, 1),tensorize1SiteMatrixKroneker(nSites, 2, 1)) 
           
    for i in range(2, nSites,1):
        xxyy = xxyy+np.dot(tensorize1SiteMatrixKroneker(nSites, i, 1),tensorize1SiteMatrixKroneker(nSites, i+1, 1))
    
    return np.dot(expm(-1j*0*X),expm((-1j*T*(Z+g*xxyy)))) 

def states_cropXX(phiInitFull, Time, N):
    A = np.array([phiInitFull])
    for i in range(0, Time-2,1):
        A = np.append(A, [np.dot(U,A[i])], 0)
        G = GfuncXX(nSites,alpha,g,T/N,delta)
    for i in range(1,N):
        A = np.append(A, [np.dot(G,A[-1])], 0)
    return A

def transponiren(vector):
    a = np.zeros((size(vector)), dtype=np.complex)[newaxis, :]
    a = a.T
    a=a-a
    for i in range(0, size(vector),1):
        a[i] = np.complex128(vector[i])
    return a

# %%
def density_Matrix(phiInitFull):
    return np.kron(phiInitFull, conjugate(phiInitFull)).reshape(size(phiInitFull),size(phiInitFull))

def entropy(phiInitFull):
    X=density_Matrix(phiInitFull)
    return -(X*log(X)).trace()

# %%
def Partial_Entropy(Vector):
    RHO = density_Matrix(Vector)
    #print(RHO)
    Reduced_matrix = [[RHO[0][0]+RHO[1][1], RHO[0][2]+RHO[1][3]], [RHO[2][0]+RHO[3][1], RHO[2][2]+RHO[3][3]]]
    #print(Reduced_matrix)
    eigvals, eigvecs = la.eig(Reduced_matrix)
    eigvals = real(eigvals)
    nzvals = eigvals[eigvals != 0]
    #print(nzvals)
    logvals = []
    for i in nzvals:
        #print(i)
        logvals.append(log(sqrt(i**2)))
    #print(logvals)
    T = float(real(-sum(nzvals * logvals)))
    return T

# %%
def Floquet_eigenvalues(U):
    evals, evecs = la.eig(U)
    eargs = angle(evals)

    eargs += (eargs <= -pi) * (2 * pi) + (eargs > pi) * (-2 * pi)
    e_quasi = -eargs / T

    if sort:
        order = np.argsort(-e_quasi)
    else:
        order = list(range(len(evals)))

    kets_order = [np.matrix(evecs[:, o]).T for o in order]

    return kets_order, e_quasi[order]

# %%
def matrix_chop(matrix):
    T = []
    for i in matrix:
        T.append(chop(i))
    return T


# %%
def chop(expr, *, max=0.0001):
    return [round(i,3) if abs(i) > max else 0 for i in expr]

# %%
def concurrence(RHO):
    rhot = np.dot(np.dot(kron(PauliMatrix(2),PauliMatrix(2)),conj(RHO)),kron(PauliMatrix(2),PauliMatrix(2)))
    eigs = la.fractional_matrix_power(np.dot(np.dot(la.fractional_matrix_power(RHO, 1/2),rhot),la.fractional_matrix_power(RHO, 1/2)),1/2)
    evals, evecs = la.eig(eigs) 
    evals = chop(sort(evals))
    return (max(0,evals[3]-evals[2]-evals[1]-evals[0]))

# %%
def matual_variance(A, B, psi):
    """
    Return the matual variance of the A and B operators and state vector psi.
    """
    return 1/2*(expect(commutator(A,B, kind="anti") , psi)) - expect(A, psi)*expect(B, psi)

def SR_uncertainty(A, B, psi):
    """
    Return the right-hand side part of the Robertsonâ€“SchrÃ¶dinger uncertainty relation for
    two operators A and B and state vector psi.
    """
    return abs(1/2*(expect(commutator(A,B, kind="anti") , psi)) - expect(A, psi)*expect(B, psi))**2  + abs(1/2/1j*(expect(commutator(A,B, kind="normal") , psi)))**2 

def correlation_coefficient(A, B, psi):
    """
    Return the correlation coefficient of the A and B operators and state vector psi.
    """
    if matual_variance(A, B, psi) == 0:
        return 0
    else:
        return matual_variance(A, B, psi)/sqrt(variance(A, psi))/sqrt(variance(B, psi))
    
def correlation_efficiency(r):
    """
    Return the correlation coefficient of the A and B operators and state vector psi.
    """
    if r == 1:
        return np.inf
    else:
        return  1/(1-r**2)
    
def SR_uncertainty_ebobo(A, B, psi):
    """
    Return the right-hand side part of the Robertsonâ€“SchrÃ¶dinger uncertainty relation for
    two operators A and B and state vector psi but in the strange representation of Visotsky.
    """
    #if correlation_coefficient(A, B, psi) == 1:
        #return 
    #else:
    return abs(expect(commutator(A,B, kind="normal") , psi))**2/4/(1-correlation_coefficient(A, B, psi)**2)

def SR_uncertainty_no_corr(A, B, psi):
    """
    Return the right-hand side part of the Robertsonâ€“SchrÃ¶dinger uncertainty relation for
    two operators A and B and state vector psi but in the strange representation of Visotsky.
    """
    #if correlation_coefficient(A, B, psi) == 1:
        #return 
    #else:
    return abs(expect(commutator(A,B, kind="normal") , psi))**2/4


def correlation_coefficient_new(A, B, psi):
    """
    Return the anti correlation coefficient of the A and B operators and state vector psi.
    """
    return expect(A, psi)*expect(B, psi)/(sqrt(variance(A, psi))*sqrt(variance(B, psi)))

def correlation_efficiency_new(rp):
    """
    Return the anti correlation coefficient of the A and B operators and state vector psi.
    """
    return 1/(1+rp)

# %%
def stationary_times(rho, H, n):
    '''
    rho - the density matrix of the state
    H - Hamiltonian of the system
    n - number of the stationarity times to resolve   (depends on the number of first integrals/integral of motion)
    '''
    #drhodt = hbar/1j*commutator(H, rho, kind='normal')
    drhodt = 1/1j*(H*rho-rho*H)/hbar
    times = []
    for i in arange(n):
        if trace(rho**i * drhodt**2) == 0 :
            times.append(inf)
        else:
            times.append(sqrt(1/trace(rho**i * drhodt**2)))
    return times

# %%


# %%
nSites = 2

eps=0.6                 #unperfection of pulses
alpha = np.pi/2-eps
w = 0.0                   #disorder
delta = deltaF(w, nSites)
g = 0.5                  #Interaction
T = 1                     # Period

timess=101
times = np.linspace(1, timess, timess)

# %%
U=Ufunc_all_to_all(nSites,alpha, g, T, delta)

evals, evecs = la.eig(U)
Fl_eig = chop(real(-1j*log(evals)))
Fl_vec = evecs

print(Fl_eig)
#print(matrix_chop(Fl_vec))

# %% [markdown]
# # Variable Parameters  - eps

# %%
phiInitFull = np.full((2**nSites), 0, dtype = complex)  
phiInitFull[0] = 1                                         ##initial state


#phiInitFull = np.full((2**nSites), 0, dtype = complex)  
#phiInitFull[3] = 1/np.sqrt(2)                                         ##initial state
#phiInitFull[0] = 1/np.sqrt(2)


#phiInitFull = np.full((2**nSites), 0, dtype = complex)  
#phiInitFull[1] = 1/np.sqrt(2)                                         ##initial state
#phiInitFull[2] = 1/np.sqrt(2)

#phiInitFull = ((basis(4, 0) + basis(4, 1)).unit()+(basis(4, 2) + basis(4, 3)).unit()).unit()

#phiInitFull = np.full((2**nSites), 0, dtype = complex)  
#phiInitFull[0] = 0.5                                        ##initial state
#phiInitFull[1] = 0.5
#phiInitFull[2] = 0.5
#phiInitFull[3] = 0.5

# %%
Qobj(phiInitFull)

# %%
nSites = 2

eps_steps = 600
eps=np.linspace(0.00, 0.2, eps_steps)        #unperfection of pulses
alpha = np.pi/2-eps
w = 0.00                                        #disorder
delta = deltaF(w, nSites)
g = 0.05                             #Interaction
T = 1  
time_steps = 150
times = np.linspace(1, time_steps, time_steps)

# %%
Observables = np.zeros((eps_steps,time_steps), dtype=float)
PEntropy = np.zeros((eps_steps,time_steps), dtype=float)
RHO = np.zeros((eps_steps,time_steps,2**nSites,2**nSites), dtype=list)
Statess = np.zeros((eps_steps,time_steps,2**nSites), dtype=list)
Stationary_Times = np.zeros((eps_steps, time_steps, nSites), dtype=complex)

f = IntProgress(min=0, max=eps_steps) # instantiate the bar
display(f) # display the bar

sigZOp = tensorize1SiteMatrixKroneker(nSites, 1, 3)
for i in range(2, nSites+1,1):
    sigZOp = sigZOp + tensorize1SiteMatrixKroneker(nSites, i, 3)
    
for alpha_id, alpha_value in enumerate(alpha): 
    U=Ufunc_all_to_all(nSites,alpha_value,g,T,delta)
    Final = states(phiInitFull,time_steps)                         ## Evolution of states

    observables = []
    vectorrs = []
    rho_s = [] 
    stat_times = []
      
    for i in Final:
        rho_s.append(density_Matrix(i))
        observables.append(np.dot(np.dot(np.conjugate(i).T,sigZOp),i).real)
        vectorrs.append(Partial_Entropy(i))
        stat_times.append(stationary_times(Qobj(density_Matrix((i))), U, nSites))
        
    Statess[alpha_id] = Final
    f.value += 1
    Observables[alpha_id] = observables 
    PEntropy[alpha_id] = vectorrs
    RHO[alpha_id] = rho_s
    Stationary_Times[alpha_id] = stat_times
    #Correlation_Coefficient[alpha_id] = correlation_coefficient

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(2,1,figsize=(6, 10))
p = axes[0].pcolor(times, eps, Observables, cmap=cm.bwr, shading='auto')
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
axes[0].set_xlim((1, time_steps))
cb = fig.colorbar(p, ax=axes[0])
cb.set_label(r'$\sigma_z$ projection', labelpad=20, rotation=270, fontsize=24, **hfont)
cb.ax.tick_params(labelsize=18)
ymin, ymax = axes[0].get_ylim()
axes[0].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[0].get_xlim()
axes[0].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))

p = axes[1].pcolor(times, eps, PEntropy, cmap=cm.Reds, shading='auto')
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[1])
cb.set_label(r'$S$', labelpad=20, rotation=0, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[1].get_ylim()
axes[1].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[1].get_xlim()
axes[1].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

# %%
number =  65 #65*2 #222 #65  # 55, 109, 154 , 244
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(2,1,figsize=(12, 10))
p = axes[0].plot(times, Observables[number], 'r', linewidth=1.0)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\langle \hat{\sigma}_z \rangle$', fontsize=20, rotation=90, **hfont)
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes[0].set_xlim(0.0,time_steps)

p = axes[1].plot(times, PEntropy[number], 'c', linewidth=3.0)
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'$S$', fontsize=20, **hfont)
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[1].get_xlim()
axes[1].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes[1].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[1].set_xlim(0.0,time_steps)

# %% [markdown]
# ### Matual variance and Robertsonâ€“SchrÃ¶dinger uncertainty calculation

# %%
sx1  = Qobj(tensor(sigmax(), qeye(2)).full())    # \sigma_x operator of the 1t qubit
sx2  = Qobj(tensor(qeye(2), sigmax()).full())    # \sigma_x operator of the 2d qubit

sy1  = Qobj(tensor(sigmay(), qeye(2)).full())    # \sigma_y operator of the 1t qubit
sy2  = Qobj(tensor(qeye(2), sigmay()).full())    # \sigma_y operator of the 2d qubit

sz1  = Qobj(tensor(sigmaz(), qeye(2)).full())    # \sigma_z operator of the 1t qubit
sz2  = Qobj(tensor(qeye(2), sigmaz()).full())    # \sigma_z operator of the 2d qubit

# %%
phi_test = Qobj(Statess[number][0])
phi_test

# %%
commutator(sz1,sz2, kind="normal")

# %%
expect(commutator(sz1,sz2, kind="normal") , phi_test)

# %%
commutator(sz1,sz2, kind="anti")

# %%
expect(commutator(sz1,sz2, kind="anti") , phi_test) - expect(sz1, phi_test)*expect(sz2, phi_test)

# %%
2*expect(sz1*sz2 , phi_test) - expect(sz1, phi_test)*expect(sz2, phi_test)

# %%
print('Expectation value of the  first qubit \sigma_z: ', round(expect(sz1, phi_test), 4))
print('Expectation value of the second qubit \sigma_z: ', round(expect(sz2, phi_test), 4))
print('Variance of the  first qubit \sigma_z: ', round(sqrt(variance(sz1, phi_test)), 4))
print('Variance of the second qubit \sigma_z: ', round(sqrt(variance(sz2, phi_test)), 4))

print('Matual variance of two qubits: ', matual_variance(sz1, sz2, phi_test))
print('Robertsonâ€“SchrÃ¶dinger uncertainty of two qubits: ', SR_uncertainty(sz1, sz2, phi_test))
print('Correlation coefficient for two qubits: ', correlation_coefficient(sz1, sz2, phi_test))
print('Correlation efficiency for two qubits: ', correlation_efficiency(correlation_coefficient(sz1, sz2, phi_test)))

print('Robertsonâ€“SchrÃ¶dinger uncertainty of two qubits Ebobo: ', SR_uncertainty_ebobo(sz1, sz2, phi_test))
print('Robertsonâ€“SchrÃ¶dinger uncertainty of two qubits no correlation: ', SR_uncertainty_no_corr(sz1, sz2, phi_test))

# %%
operator1 = sz1
operator2 = sz2

Exp1 = []
Exp2 = []
Var1 = []
Var2 = []
RS_left = []
Mat_Var = []
RS_unc = []
Cor_coeff = []
Cor_eff = []

#RS_unc_ebobo = []
#RS_unc_no_corr = []

New_cor_coeff = []
New_Cor_eff = []
RS_left_sqrt = []
RS_right_new_coeff = []

Anticommmute = []
Commmute = []


for i in Statess[number]:
    phi_test = Qobj(i)
    Exp1.append(expect(operator1, phi_test))
    Exp2.append(expect(operator2, phi_test))
    Var1.append(sqrt(variance(operator1, phi_test)))
    Var2.append(sqrt(variance(operator2, phi_test)))
    RS_left.append(variance(operator1, phi_test)*variance(operator2, phi_test))
    Mat_Var.append(matual_variance(operator1, operator2, phi_test))
    RS_unc.append(SR_uncertainty(operator1, operator2, phi_test))
    Cor_coeff.append(correlation_coefficient(operator1, operator2, phi_test))
    Cor_eff.append(correlation_efficiency(correlation_coefficient(operator1, operator2, phi_test)))
    #RS_unc_ebobo.append(SR_uncertainty_ebobo(operator1, operator2, phi_test))
    #RS_unc_no_corr.append(SR_uncertainty_no_corr(operator1, operator2, phi_test))
    
    New_cor_coeff.append(correlation_coefficient_new(operator1, operator2, phi_test))
    New_Cor_eff.append(correlation_efficiency_new(correlation_coefficient_new(operator1, operator2, phi_test)))
    
    RS_left_sqrt.append(sqrt(variance(operator1, phi_test))*sqrt(variance(operator2, phi_test)))
    RS_right_new_coeff.append(1/2*correlation_efficiency_new(correlation_coefficient_new(operator1, operator2, phi_test))* expect(commutator(operator1,operator2, kind="anti") , phi_test))    
    
    Anticommmute.append(expect(commutator(sz1,sz2, kind="anti"), Qobj(i)))
    Commmute.append(expect(commutator(sz1,sz2, kind="normal"), Qobj(i)))

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(1,1,figsize=(12, 5))

#p = axes.plot(times, Exp1, 'r', linewidth=1.0, label="Expectation value")
p = axes.plot(times, Var1, 'c', linewidth=1.0, label="Variance")
p = axes.plot(times, Mat_Var, 'b', linewidth=1.0, label="Matual variance")

p = axes.plot(times, RS_unc, 'g', linewidth=1.0, label="Inequality Full Right part")
p = axes.plot(times, RS_left, 'g--', linewidth=1.0, label="Inequality Left part")

p = axes.plot(times, RS_left_sqrt, 'r', linewidth=1.0, label="Left part New")
p = axes.plot(times, RS_right_new_coeff, 'r--', linewidth=1.0, label="Inequality Right part New")

p = axes.plot(times, Anticommmute, 'd--', linewidth=1.0, label="Anticommutator")


axes.set_xlabel(r'$n$', fontsize=20, **hfont)
axes.set_ylabel(r'parameter value', fontsize=20, rotation=90, **hfont)
axes.tick_params(axis='x', labelsize=20)
axes.tick_params(axis='y', labelsize=20)
axes.set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes.set_xlim(0.0,time_steps)
axes.legend()

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(1,1,figsize=(12, 5))

p = axes.plot(times, Cor_coeff, 'b', linewidth=3.0, label="Boson correlation coefficient")
p = axes.plot(times, New_Cor_eff, 'r', linewidth=3.0, label="Fermion correlation coefficient")

axes.set_xlabel(r'$n$', fontsize=20, **hfont)
axes.set_ylabel(r'parameter value', fontsize=20, rotation=90, **hfont)
axes.tick_params(axis='x', labelsize=20)
axes.tick_params(axis='y', labelsize=20)
axes.set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes.set_xlim(0.0,time_steps)
axes.legend()

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(1,1,figsize=(12, 5))

p = axes.plot(times, Cor_eff, 'b', linewidth=3.0, label="Boson correlation efficiency")

p = axes.plot(times, New_Cor_eff, 'r', linewidth=3.0, label="Fermion correlation efficiency")

axes.set_xlabel(r'$n$', fontsize=20, **hfont)
axes.set_ylabel(r'parameter value', fontsize=20, rotation=90, **hfont)
axes.tick_params(axis='x', labelsize=20)
axes.tick_params(axis='y', labelsize=20)
axes.set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes.set_xlim(0.0,time_steps)
axes.set_ylim(0.0,5)
axes.legend()

# %% [markdown]
# Fermion $\frac{1}{1+r^+},  r^+ = \frac{ \langle A \rangle  \langle B \rangle}{\sigma_A \sigma_B}$
# 
# Boson $\frac{1}{1-r^2},  r = \frac{ \sigma_{AB}}{\sigma_A \sigma_B}$

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(9,1,figsize=(12, 50))
p = axes[0].plot(times, Exp1, 'r', linewidth=1.0)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\langle \hat{\sigma}_{z1} \rangle$', fontsize=20, rotation=90, **hfont)
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes[0].set_xlim(0.0,time_steps)

p = axes[1].plot(times, Exp2, 'r', linewidth=1.0)
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'$\langle \hat{\sigma}_{z2} \rangle$', fontsize=20, rotation=90, **hfont)
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
axes[1].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes[1].set_xlim(0.0,time_steps)

p = axes[2].plot(times, Var1, 'c', linewidth=3.0)
axes[2].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[2].set_ylabel(r'$\sigma_{\sigma_{z1}}$', fontsize=20, **hfont)
axes[2].tick_params(axis='x', labelsize=20)
axes[2].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[2].get_xlim()
axes[2].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[2].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[2].set_xlim(0.0,time_steps)

p = axes[3].plot(times, Var2, 'c', linewidth=3.0)
axes[3].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[3].set_ylabel(r'$\sigma_{\sigma_{z2}}$', fontsize=20, **hfont)
axes[3].tick_params(axis='x', labelsize=20)
axes[3].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[3].get_xlim()
axes[3].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[3].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[3].set_xlim(0.0,time_steps)

p = axes[4].plot(times, Mat_Var, 'c', linewidth=3.0)
axes[4].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[4].set_ylabel(r'$\sigma_{\sigma_{z1,z2}}$', fontsize=20, **hfont)
axes[4].tick_params(axis='x', labelsize=20)
axes[4].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[4].get_xlim()
axes[4].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[4].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[4].set_xlim(0.0,time_steps)

p = axes[5].plot(times, RS_unc, 'c', linewidth=3.0, label="Right part")
p = axes[5].plot(times, RS_left, 'r', linewidth=3.0, label="Left part")
axes[5].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[5].set_ylabel(r'RS uncertainty', fontsize=20, **hfont)
axes[5].tick_params(axis='x', labelsize=20)
axes[5].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[5].get_xlim()
axes[5].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[5].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[5].set_xlim(0.0,time_steps)
axes[5].legend()

p = axes[6].plot(times, Cor_coeff, 'c', linewidth=3.0)
axes[6].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[6].set_ylabel(r'Correlation coefficient', fontsize=20, **hfont)
axes[6].tick_params(axis='x', labelsize=20)
axes[6].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[6].get_xlim()
axes[6].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[6].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[6].set_xlim(0.0,time_steps)

p = axes[7].plot(times, RS_unc_ebobo, 'c', linewidth=3.0)
axes[7].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[7].set_ylabel(r'RS uncertainty Ebobo', fontsize=20, **hfont)
axes[7].tick_params(axis='x', labelsize=20)
axes[7].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[7].get_xlim()
axes[7].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[5].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[7].set_xlim(0.0,time_steps)

p = axes[8].plot(times, RS_unc_no_corr, 'c', linewidth=3.0)
axes[8].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[8].set_ylabel(r'RS uncertainty no correlation', fontsize=20, **hfont)
axes[8].tick_params(axis='x', labelsize=20)
axes[8].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[8].get_xlim()
axes[8].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[5].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[8].set_xlim(0.0,time_steps)

# %%
Correlation_Coefficient = np.zeros((eps_steps,time_steps), dtype=float)
AntiCorrelation_Coefficient = np.zeros((eps_steps,time_steps), dtype=float)
AntiCommutator = np.zeros((eps_steps,time_steps), dtype=float)

Left_part = np.zeros((eps_steps,time_steps), dtype=float)
Right_part_full = np.zeros((eps_steps,time_steps), dtype=float)
Right_part_anti = np.zeros((eps_steps,time_steps), dtype=float)

# %%
for i_id, i_value in enumerate(Statess):
    for j_id, j_value in enumerate(i_value): 
        Correlation_Coefficient[i_id][j_id] = correlation_coefficient(operator1, operator2, Qobj(j_value))
        AntiCorrelation_Coefficient[i_id][j_id] = correlation_coefficient_new(operator1, operator2, Qobj(j_value))
        
        AntiCommutator[i_id][j_id] = expect(commutator(operator1,operator2, kind="anti"), Qobj(j_value))
        
        Left_part[i_id][j_id] = np.sqrt(variance(operator1, Qobj(j_value)))*np.sqrt(variance(operator2, Qobj(j_value)))
        Right_part_full[i_id][j_id] = np.sqrt(SR_uncertainty(operator1, operator2, Qobj(j_value)))
        Right_part_anti[i_id][j_id] = 1/4*correlation_efficiency_new(correlation_coefficient_new(operator1, operator2, Qobj(j_value)))**2 * expect(commutator(operator1,operator2, kind="anti")**2 , Qobj(j_value))    

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(3,1,figsize=(6, 15))
p = axes[0].pcolor(times, eps, Observables, cmap=cm.bwr, shading='auto')
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
axes[0].set_xlim((1, time_steps))
cb = fig.colorbar(p, ax=axes[0])
cb.set_label(r'$\sigma_z$ projection', labelpad=20, rotation=270, fontsize=24, **hfont)
cb.ax.tick_params(labelsize=18)
ymin, ymax = axes[0].get_ylim()
axes[0].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[0].get_xlim()
axes[0].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))

p = axes[1].pcolor(times, eps, Correlation_Coefficient, cmap=cm.hot, shading='auto')
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[1])
cb.set_label(r'Correlation Coefficient', labelpad=20, rotation=270, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[1].get_ylim()
axes[1].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[1].get_xlim()
axes[1].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

p = axes[2].pcolor(times, eps, AntiCorrelation_Coefficient, cmap=cm.hot, shading='auto', vmin=0, vmax=3)
axes[2].tick_params(axis='x', labelsize=20)
axes[2].tick_params(axis='y', labelsize=20)
axes[2].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[2].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[2])
cb.set_label(r'Anti Correlation Coefficient', labelpad=20, rotation=270, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[2].get_ylim()
axes[2].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[2].get_xlim()
axes[2].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(1,1,figsize=(6, 5))
p = axes.pcolor(times, eps, AntiCommutator, cmap=cm.bwr, shading='auto')
axes.tick_params(axis='x', labelsize=20)
axes.tick_params(axis='y', labelsize=20)
axes.set_xlabel(r'$n$', fontsize=20, **hfont)
axes.set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
axes.set_xlim((1, time_steps))
cb = fig.colorbar(p, ax=axes)
cb.set_label(r'Anti Commutator', labelpad=20, rotation=270, fontsize=24, **hfont)
cb.ax.tick_params(labelsize=18)
ymin, ymax = axes.get_ylim()
axes.set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes.get_xlim()
axes.set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(1,3,figsize=(26, 6))
p = axes[0].pcolor(times, eps, Left_part, cmap=cm.hot, shading='auto')
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
axes[0].set_xlim((1, time_steps))
cb = fig.colorbar(p, ax=axes[0])
cb.set_label(r'Left part', labelpad=20, rotation=270, fontsize=24, **hfont)
cb.ax.tick_params(labelsize=18)
ymin, ymax = axes[0].get_ylim()
axes[0].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[0].get_xlim()
axes[0].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))

p = axes[1].pcolor(times, eps, Right_part_full, cmap=cm.hot, shading='auto')
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[1])
cb.set_label(r'Right part full', labelpad=20, rotation=270, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[1].get_ylim()
axes[1].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[1].get_xlim()
axes[1].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

p = axes[2].pcolor(times, eps, Right_part_anti, cmap=cm.hot, shading='auto')
axes[2].tick_params(axis='x', labelsize=20)
axes[2].tick_params(axis='y', labelsize=20)
axes[2].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[2].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[2])
cb.set_label(r'Right part anti', labelpad=20, rotation=270, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[2].get_ylim()
axes[2].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[2].get_xlim()
axes[2].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

# %% [markdown]
# $\sigma_A \sigma_B \ge \frac{1}{4} \langle \{A,B\}\rangle^2 \frac{1}{(1+r^+)^2},  r^+ = \frac{ \langle A \rangle  \langle B \rangle}{\sigma_A \sigma_B}$

# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(1,1,figsize=(12, 5))

p = axes.plot(times, Right_part_anti[number], 'c', linewidth=3.0, label="Right part anti")
p = axes.plot(times, Right_part_full[number], 'r', linewidth=3.0, label="Right part full")
p = axes.plot(times, Left_part[number], 'g', linewidth=3.0, label="Left part")
axes.set_xlabel(r'$n$', fontsize=20, **hfont)
axes.set_ylabel(r'RS uncertainty new', fontsize=20, **hfont)
axes.tick_params(axis='x', labelsize=20)
axes.tick_params(axis='y', labelsize=20)
xmin, xmax = axes.get_xlim()
axes.set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[5].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes.set_xlim(0.0,time_steps)
axes.legend()

# %% [markdown]
# $\sigma_A \sigma_B \ge \frac{1}{2} \langle \{A,B\}\rangle \frac{1}{1+r^+},  r^+ = \frac{ \langle A \rangle  \langle B \rangle}{\sigma_A \sigma_B}$

# %%


# %%


# %% [markdown]
# ### Density matrix visualization

# %%
def real_imagination(matrix):
    new_re = np.zeros((size(matrix[0]),size(matrix[0])), dtype=np.float)
    new_im = np.zeros((size(matrix[0]),size(matrix[0])), dtype=np.float)
    full = np.zeros((size(matrix[0]),size(matrix[0])), dtype=np.complex)
    for i in arange(size(matrix[0])):
        for j in arange(size(matrix[0])):
            new_re[i][j] = matrix[i][j].real
            new_im[i][j] = matrix[i][j].imag
            full[i][j] = matrix[i][j].real+matrix[i][j].imag*1j
    return new_re, new_im, full    

# %%
line = 109
period = 31

print(Observables[line][period])
print(PEntropy[line][period])

# %%
Test = RHO[line][period]

# %%
matrix_chop(real_imagination(Test)[0])

# %%
matrix_chop(real_imagination(Test)[1])

# %%
matrix_chop(real_imagination(Test)[2])

# %%
Test=matrix_chop(real_imagination(Test)[2])

# %%
evals, evecs = la.eig(Test)
Fl_vec = evecs.T
print(chop(real(-1j*log(evals))))
print(matrix_chop(Fl_vec))

# %%
chop(real(-1j*log(evals)))[1]/chop(real(-1j*log(evals)))[3]

# %%


# %%


# %%
U=Ufunc_all_to_all(nSites,alpha[line],g,T,delta)
evals, evecs = la.eig(U)
Fl_vec = evecs.T
print(chop(real(-1j*log(evals))))
print(matrix_chop(Fl_vec))

# %%


# %%
names = ['00', '01', '10', '11']

compare = [5,14,23]    #slope
compare = [0,10,20,31]    #platou

hfont = {'fontname':'Arial'}
fig, ax = plt.subplots(4,2,figsize=(6, 18))
    
cax = ax[0,0].matshow(real_imagination(RHO[line][compare[0]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[0,1].matshow(real_imagination(RHO[line][compare[0]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (PEntropy[line][compare[0]])
cax = ax[1,0].matshow(real_imagination(RHO[line][compare[1]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[1,1].matshow(real_imagination(RHO[line][compare[1]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (PEntropy[line][compare[1]])
cax = ax[2,0].matshow(real_imagination(RHO[line][compare[2]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[2,1].matshow(real_imagination(RHO[line][compare[2]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (PEntropy[line][compare[2]])
cax = ax[3,0].matshow(real_imagination(RHO[line][compare[3]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[3,1].matshow(real_imagination(RHO[line][compare[3]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (PEntropy[line][compare[3]])


# %%


# %%


# %%
names = ['00', '01', '10', '11']

for i in range(0, 99,1):
    hfont = {'fontname':'Arial'}
    fig, ax = plt.subplots(1,2,figsize=(6, 6))
    
    cax = ax[0].matshow(real_imagination(RHO[line][i])[0], vmin=-1, vmax=1, cmap=cm.bwr)
    cax = ax[1].matshow(real_imagination(RHO[line][i])[1], vmin=-1, vmax=1, cmap=cm.bwr)
    #fig.colorbar(cax)
    ticks = numpy.arange(0,4,1)
    ax[0].set_xticks(ticks)
    ax[0].set_yticks(ticks)
    ax[0].set_xticklabels(names)
    ax[0].set_yticklabels(names)
    ax[1].set_xticks(ticks)
    ax[1].set_yticks(ticks)
    ax[1].set_xticklabels(names)
    ax[1].set_yticklabels(names)
    plt.show()
    print (i)
    print (PEntropy[line][i])
    #print (RHO[450][i])
    #print (" ")

# %%


# %%


# %% [markdown]
# # Floquet Eigenvalues analysis

# %%
nSites = 2

eps_steps = 500
eps=np.linspace(0.0, 0.2, eps_steps)        #unperfection of pulses
alpha = np.pi/2-eps
w = 0.0                                        #disorder
delta = deltaS(w, nSites)
g = 0.05                            #Interaction
T = 1  

# %%
Fl_eig = np.zeros((eps_steps,2**nSites), dtype=np.float)
Fl_vec = np.zeros((eps_steps,2**nSites,2**nSites), dtype=np.complex)
Fl_eig_ent = np.zeros((eps_steps), dtype=np.float)
FL_matrix = np.zeros((eps_steps,2**nSites,2**nSites), dtype=list)

f = IntProgress(min=0, max=eps_steps) # instantiate the bar
display(f) # display the bar
    
for alpha_id, alpha_value in enumerate(alpha): 
    U=Ufunc_all_to_all(nSites,alpha_value,g,T,delta)
    evals, evecs = la.eig(U)
           
    f.value += 1
    Fl_eig[alpha_id] = chop(real(-1j*log(evals)))
    Fl_vec[alpha_id] = evecs.T
    Fl_eig_ent[alpha_id] = Partial_Entropy(evecs.T)
    FL_matrix[alpha_id]  = U

# %%
number =   55     #109  154
print(Fl_eig[number])
print(matrix_chop(Fl_vec[number]))

# %%
Test = FL_matrix[number]

# %%
matrix_chop(real_imagination(Test)[0])

# %%
matrix_chop(real_imagination(Test)[1])

# %%
matrix_chop(real_imagination(Test)[2])

# %%


# %%
names = ['00', '01', '10', '11']

compare = [5,14,23]    
compare = [1,100,200,300]    

hfont = {'fontname':'Arial'}
fig, ax = plt.subplots(4,2,figsize=(6, 18))
    
cax = ax[0,0].matshow(real_imagination(FL_matrix[compare[0]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[0,1].matshow(real_imagination(FL_matrix[compare[0]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (Fl_eig[compare[0]])
cax = ax[1,0].matshow(real_imagination(FL_matrix[compare[1]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[1,1].matshow(real_imagination(FL_matrix[compare[1]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (Fl_eig[compare[1]])
cax = ax[2,0].matshow(real_imagination(FL_matrix[compare[2]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[2,1].matshow(real_imagination(FL_matrix[compare[2]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (Fl_eig[compare[2]])
cax = ax[3,0].matshow(real_imagination(FL_matrix[compare[3]])[0], vmin=-1, vmax=1, cmap=cm.bwr)
cax = ax[3,1].matshow(real_imagination(FL_matrix[compare[3]])[1], vmin=-1, vmax=1, cmap=cm.bwr)
print (Fl_eig[compare[3]])


# %%
names = ['00', '01', '10', '11']

for i in range(0, 499,1):
    hfont = {'fontname':'Arial'}
    fig, ax = plt.subplots(1,2,figsize=(6, 6))
    
    cax = ax[0].matshow(real_imagination(FL_matrix[i])[0], vmin=-1, vmax=1, cmap=cm.bwr)
    cax = ax[1].matshow(real_imagination(FL_matrix[i])[1], vmin=-1, vmax=1, cmap=cm.bwr)
    #fig.colorbar(cax)
    ticks = numpy.arange(0,4,1)
    ax[0].set_xticks(ticks)
    ax[0].set_yticks(ticks)
    ax[0].set_xticklabels(names)
    ax[0].set_yticklabels(names)
    ax[1].set_xticks(ticks)
    ax[1].set_yticks(ticks)
    ax[1].set_xticklabels(names)
    ax[1].set_yticklabels(names)
    plt.show()
    print (i)
    print (Fl_eig[i])

# %%
hfont = {'fontname':'Arial'}
fig, axes = plt.subplots(1,1,figsize=(6, 4))

for i in np.linspace(0,2**nSites-1,2**nSites):

    p = axes.plot(eps, Fl_eig.T[int(i)], linewidth=2.0)

axes.set_xlabel(r'$\epsilon$', fontsize=16, **hfont)
axes.set_ylabel(r'Floquet Eigenvalues', fontsize=16, **hfont)

xmin, xmax = axes.get_xlim()
axes.set_xticks(np.round(np.linspace(xmin, xmax, 5), 2))

# %%


# %% [markdown]
# # THE QUASIENERGIES OF TWO-INTERACTING QUBITS

# %%
def function_F(epsilon,g):
    F = np.zeros((4,4), dtype=np.complex)
    U_e_1 = np.zeros((2,2), dtype=np.complex)
    U_e = np.zeros((4,4), dtype=np.complex)
    U_g = np.zeros((4,4), dtype=np.complex)
    
    U_g[0,0] = 1
    U_g[1,1] = cos(2*g)
    U_g[2,2] = cos(2*g)
    U_g[1,2] = 1j*sin(2*g)
    U_g[2,1] = 1j*sin(2*g)

    U_e_1[0,0] = sin(epsilon)
    U_e_1[1,1] = sin(epsilon)
    U_e_1[0,1] = -1j*cos(epsilon)
    U_e_1[1,0] = -1j*cos(epsilon)

    U_e = np.kron(U_e_1,U_e_1)

    F = np.dot(U_g,U_e)
    
    return F

# %%
eps = 0.04
g   = 0.05 

# %%
F = function_F(eps,g)
evals, evecs = la.eig(F)

# %%
eps_steps = 500
eps=np.linspace(0.001, 0.2, eps_steps)        #unperfection of pulses
g = 0.05                                     #Interaction

# %%
eigenenergies = np.zeros((eps_steps,4), dtype=np.complex)
for e_id, e_value in enumerate(eps): 
    evals, evecs = la.eig(function_F(e_value,g))
    eigenenergies[e_id] = evals

# %%
hfont = {'fontname':'Arial'}
fig, axes = plt.subplots(1,1,figsize=(6, 4))

for i in np.linspace(0,1,2):

    p = axes.plot(eps, eigenenergies.T[int(i)], linewidth=2.0)

axes.set_xlabel(r'$\epsilon$', fontsize=16, **hfont)
axes.set_ylabel(r'Floquet Eigenvalues', fontsize=16, **hfont)

xmin, xmax = axes.get_xlim()
axes.set_xticks(np.round(np.linspace(xmin, xmax, 5), 2))

# %%
hfont = {'fontname':'Arial'}
fig, axes = plt.subplots(1,1,figsize=(6, 4))

p = axes.plot(eps, np.pi*4*(eigenenergies.T[0])/eigenenergies.T[1], linewidth=2.0)

axes.set_xlabel(r'$\epsilon$', fontsize=16, **hfont)
axes.set_ylabel(r'Floquet Eigenvalues', fontsize=16, **hfont)

xmin, xmax = axes.get_xlim()
axes.set_xticks(np.round(np.linspace(xmin, xmax, 5), 2))

# %% [markdown]
# # Substraction

# %%
nSites = 2

eps_steps = 500
eps=np.linspace(0.00, 0.2, eps_steps)        #unperfection of pulses
alpha = np.pi/2-eps
w = 0.00                                        #disorder
delta = deltaF(w, nSites)
g = 0.0                             #Interaction
T = 1  
time_steps = 150
times = np.linspace(1, time_steps, time_steps)

# %%
delta

# %%
Observables1 = np.zeros((eps_steps,time_steps), dtype=np.float)

f = IntProgress(min=0, max=eps_steps) # instantiate the bar
display(f) # display the bar

sigZOp = tensorize1SiteMatrixKroneker(nSites, 1, 3)
for i in range(2, nSites+1,1):
        sigZOp = sigZOp + tensorize1SiteMatrixKroneker(nSites, i, 3)
    
for alpha_id, alpha_value in enumerate(alpha): 
    U=Ufunc_all_to_all(nSites,alpha_value,g,T,delta)
    phiInitFull = np.full((2**nSites), 0)
    phiInitFull[0] = 1                             ##initial state

    Final = states(phiInitFull,time_steps)                ## Evolution of states

    observables = []
      
    for i in Final:        
        observables.append(np.dot(np.dot(np.conjugate(i).T,sigZOp),i).real)
    f.value += 1
    Observables1[alpha_id] = observables

# %%
nSites = 2

eps_steps = 500
eps=np.linspace(0.00, 0.2, eps_steps)        #unperfection of pulses
alpha = np.pi/2-eps
w = 0.00                                        #disorder
delta = deltaS(w, nSites)
g = 0.05                             #Interaction
T = 1  
time_steps = 150
times = np.linspace(1, time_steps, time_steps)

# %%
delta

# %%
Observables2 = np.zeros((eps_steps,time_steps), dtype=np.float)

f = IntProgress(min=0, max=eps_steps) # instantiate the bar
display(f) # display the bar

sigZOp = tensorize1SiteMatrixKroneker(nSites, 1, 3)
for i in range(2, nSites+1,1):
    sigZOp = sigZOp + tensorize1SiteMatrixKroneker(nSites, i, 3)
    
for alpha_id, alpha_value in enumerate(alpha): 
    U=Ufunc_all_to_all(nSites,alpha_value,g,T,delta)
    phiInitFull = np.full((2**nSites), 0)
    phiInitFull[0] = 1                             ##initial state

    Final = states(phiInitFull,time_steps)                ## Evolution of states
    observables = [] 
    for i in Final:
        observables.append(np.dot(np.dot(np.conjugate(i).T,sigZOp),i).real)
    f.value += 1
    Observables2[alpha_id] = observables

# %%
x1=times

x2=np.pi/(x1)/4
x3=np.pi/(x1)/4*3
x4=np.pi/(x1)/4*5
x5=np.pi/(x1)/4*7
x6=np.pi/(x1)/4*9
x7=np.pi/(x1)/4*11
x8=np.pi/(x1)/4*13
x9=np.pi/(x1)/4*15
x10=np.pi/(x1)/4*17
x11=np.pi/(x1)/4*19
x12=np.pi/(x1)/4*21
x13=np.pi/(x1)/4*23
x14=np.pi/(x1)/4*25
x15=np.pi/(x1)/4*27
x16=np.pi/(x1)/4*29
x17=np.pi/(x1)/4*31
x18=np.pi/(x1)/4*33
x19=np.pi/(x1)/4*35
x20=np.pi/(x1)/4*37

XX = [x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15,x16,x17,x18,x19,x20]

# %%
hfont = {'fontname':'Arial'}
fig, axes = plt.subplots(1,3,figsize=(30, 8))

p = axes[0].pcolor(times, eps, Observables1, cmap=cm.bwr)

axes[0].axis('tight')
axes[0].set_xlabel(r'stroboscopic time', fontsize=24, **hfont)
axes[0].set_ylabel(r'$\epsilon$', fontsize=24, **hfont)


axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)

cb = fig.colorbar(p, ax=axes[0])
cb.set_label(r'$\sigma_z$ projection', labelpad=25, rotation=270, fontsize=16, **hfont)
cb.ax.tick_params(labelsize=18) 

#for i in arange(0,19,1):
#    axes[0].plot(x1,XX[i], '--b' , linewidth=2.0)

#------------------------------------------------------------

p = axes[1].pcolor(times, eps, Observables2, cmap=cm.bwr)

axes[1].axis('tight')
axes[1].set_xlabel(r'stroboscopic time', fontsize=24, **hfont)

axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)

cb = fig.colorbar(p, ax=axes[1])
cb.set_label(r'$\sigma_z$ projection', labelpad=25, rotation=270, fontsize=16, **hfont)
cb.ax.tick_params(labelsize=18) 


#for i in arange(0,19,1):
#    axes[1].plot(x1,XX[i], '--b' , linewidth=2.0)

#--------------------------------------------------------------

p = axes[2].pcolor(times, eps, Observables2-Observables1, cmap=cm.bwr)

axes[2].axis('tight')
axes[2].set_xlabel(r'stroboscopic time', fontsize=24, **hfont)


axes[2].tick_params(axis='x', labelsize=20)
axes[2].tick_params(axis='y', labelsize=20)

cb = fig.colorbar(p, ax=axes[2])
cb.set_label(r'$\sigma_z$ difference', labelpad=25, rotation=270, fontsize=16, **hfont)
cb.ax.tick_params(labelsize=18) 


#for i in arange(0,19,1):
#    axes[2].plot(x1,XX[i], '--b' , linewidth=2.0)

    
ymin, ymax = axes[0].get_ylim()
axes[0].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
axes[1].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
axes[2].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[0].get_xlim()
axes[0].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))
axes[1].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))
axes[2].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))


#matplotlib.pyplot.text(0.91, 0.91,'b', fontsize=24, weight="black",  verticalalignment='center', transform=axes.transAxes)
#plt.gcf().set_size_inches(20,8)
#plt.savefig("C:/neon/Simulated Tm_ substraction.pdf", bbox_inches="tight")

# %%


# %% [markdown]
# # Stationary Time Analizis

# %% [markdown]
# An interesting generalization of the Mandelstamâ€“Tamm inequality ($\Delta E \Delta t_A \ge \hbar/2$) was given by Eberly and Singh. The generalization given there is based on the description of the evolution of a closed quantum system in the framework of the quantum Liouville equation for the statistical operator (density matrix) $\rho$
# 
# ### $i\hbar \frac{\delta\rho}{\delta t} = [H, \rho]$.
# 
# In the Heisenberg picture it reads $\delta\rho/\delta t = 0 $ , meaning that the statistical operator is the integral of motion.
# 
# Let us introduce â€˜the stationarity timeâ€™ $T_0$ according to the formula:
# 
# ### $1/T_0^2 = Tr[(\frac{\delta\rho}{\delta t})^2]$.
# 

# %%


# %%
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(3,1,figsize=(6, 15))
p = axes[0].pcolor(times, eps, Observables, cmap=cm.bwr, shading='auto')
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
axes[0].set_xlim((1, time_steps))
cb = fig.colorbar(p, ax=axes[0])
cb.set_label(r'$\sigma_z$ projection', labelpad=20, rotation=270, fontsize=24, **hfont)
cb.ax.tick_params(labelsize=18)
ymin, ymax = axes[0].get_ylim()
axes[0].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[0].get_xlim()
axes[0].set_xticks(np.round(np.linspace(xmin-1, xmax, 4), 2))

p = axes[1].pcolor(times, eps, abs(Stationary_Times[:,:,0]/hbar), cmap=cm.rainbow, shading='auto', vmin=0, vmax=30)
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[1])
cb.set_label(r'$T_{st0}$', labelpad=20, rotation=0, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[1].get_ylim()
axes[1].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[1].get_xlim()
axes[1].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

p = axes[2].pcolor(times, eps, abs(Stationary_Times[:,:,1]/hbar), cmap=cm.rainbow, shading='auto', vmin=0, vmax=30)
axes[2].tick_params(axis='x', labelsize=20)
axes[2].tick_params(axis='y', labelsize=20)
axes[2].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[2].set_ylabel(r'$\epsilon$', fontsize=20, **hfont)
cb = fig.colorbar(p, ax=axes[2])
cb.set_label(r'$T_{st1}$', labelpad=20, rotation=0, fontsize=20, **hfont)
cb.ax.tick_params(labelsize=20)
ymin, ymax = axes[2].get_ylim()
axes[2].set_yticks(np.round(np.linspace(ymin, ymax, 5), 2))
xmin, xmax = axes[2].get_xlim()
axes[2].set_xticks(np.round(np.linspace(xmin-0.5, xmax-0.5, 4), 2))

# %%
plt.plot(real(Stationary_Times[number*2,:,1])/hbar)

# %%
number =  65*2 #65*2 #222 #65  # 55, 109, 154 , 244
hfont = {'fontname':'Tahoma'}
fig, axes = plt.subplots(2,1,figsize=(12, 10))
p = axes[0].plot(times, Observables[number], 'r', linewidth=1.0)
axes[0].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[0].set_ylabel(r'$\langle \hat{\sigma}_z \rangle$', fontsize=20, rotation=90, **hfont)
axes[0].tick_params(axis='x', labelsize=20)
axes[0].tick_params(axis='y', labelsize=20)
axes[0].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
axes[0].set_xlim(0.0,time_steps)

p = axes[1].plot(times, abs(Stationary_Times[number,:,0]/hbar), 'c', linewidth=3.0, label="$T_0$")
p = axes[1].plot(times, abs(Stationary_Times[number,:,1]/hbar), 'g', linewidth=3.0, label="$T_1$")
axes[1].set_xlabel(r'$n$', fontsize=20, **hfont)
axes[1].set_ylabel(r'stationary times', fontsize=20, **hfont)
axes[1].tick_params(axis='x', labelsize=20)
axes[1].tick_params(axis='y', labelsize=20)
xmin, xmax = axes[1].get_xlim()
axes[1].set_xticks(np.round(np.linspace(0, time_steps, 7), 2))
#axes[1].set_yticks(np.round(np.linspace(0, 0.6, 4), 2))
axes[1].set_xlim(0.0,time_steps)
axes[1].legend()

# %%


# %%


