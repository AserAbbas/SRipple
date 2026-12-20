"""Independent small-model continuum reference, for tests only.

Integrates the first-order displacement/traction equations using expm.
No eigenvectors, material resolvers, water kernels or assembly from the
production solvers are used. Moderate layer kh only: this transfer method
is intentionally unsuitable for thick, strongly evanescent stacks.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import root


def _state(material,k,w,scale,damping):
    rho=material.density
    if material.ds is None:
        mu=rho*material.vs**2*(1-2j*damping)
        M=rho*material.vp**2*(1-2j*damping)
    else:
        mu=rho*material.vs**2*(1-2j*material.ds)
        M=rho*material.vp**2*(1-2j*material.dp)
    la=M-2*mu
    A=np.array([[0,-1j*k,1/mu,0],[-1j*k*la/M,0,0,1/M],
        [(M-la*la/M)*k*k-rho*w*w,0,0,-1j*k*la/M],
        [0,-rho*w*w,-1j*k,0]],complex)
    d=np.array([1,1,scale,scale])
    return A*d[None,:]/d[:,None]


def boundary(profile,k,w,damping=0):
    scale=profile.halfspace.density*profile.halfspace.vs*w
    A=_state(profile.halfspace,k,w,scale,damping)
    q,E=np.linalg.eig(A)
    idx=np.flatnonzero(q.real<0)
    if len(idx)!=2:raise ValueError('ambiguous radiation subspace')
    E=E[:,idx]
    for layer in reversed(profile.layers):
        E=expm(-_state(layer,k,w,scale,damping)*layer.thickness)@E
        # QR changes basis only; reduces transfer roundoff for modest stacks.
        E=np.linalg.qr(E)[0]
    Z=np.linalg.solve(E[:2].T,E[2:].T).T
    if profile.water is not None:
        water=profile.water
        q=np.sqrt(k*k-(w/water.sound_speed)**2+0j)
        x=q*water.depth
        ratio=water.depth*(1-x*x/3) if abs(x)<1e-5 else np.tanh(x)/q
        Z[1,1]+=water.density*w*w*ratio/scale
    return Z,scale


def green(profile,k,w,damping=0):
    Z,scale=boundary(profile,k,w,damping)
    return np.linalg.solve(Z,np.array([0.,-1.]))[1]/scale


def continuum_root(profile,guess,w,damping=0,max_shift=.005):
    def fun(x):
        k=guess*(1+complex(*x))
        Z,_=boundary(profile,k,w,damping)
        d=np.linalg.det(Z)
        return [d.real,d.imag]
    solved=root(fun,[0.,0.],tol=1e-10)
    k=guess*(1+complex(*solved.x))
    Z,_=boundary(profile,k,w,damping)
    singular=np.linalg.svd(Z,compute_uv=False)
    if (not solved.success and np.linalg.norm(fun(solved.x))>1e-9) or singular[-1]/singular[0]>1e-8:
        raise AssertionError('Independent state-space root did not converge')
    if abs(k/guess-1)>max_shift:raise AssertionError('Reference root moved outside the matching window')
    return k


def modal_amplitudes(profile,pole,w,damping=0):
    # Cauchy's integral around an isolated pole of the physical response.
    # Return |k * residue| for displacement, pressure and inline strain.
    offset=abs(pole)*1e-4*np.exp(2j*np.pi*np.arange(24)/24)
    response=[]
    for delta in offset:
        k=pole+delta;Z,scale=boundary(profile,k,w,damping)
        u=np.linalg.solve(Z,np.array([0.,-1.]))/scale
        response.append(u)
    residue=np.mean(np.array(response)*offset[:,None],axis=0)
    ux,uz=np.abs(pole*residue)
    out={'ux': ux,'uz': uz,'exx': abs(pole)*ux,'p': np.nan}
    if profile.water is not None:
        water=profile.water;q=np.sqrt(pole*pole-(w/water.sound_speed)**2+0j)
        stiffness=water.density*w*w*np.tanh(q*water.depth)/q
        out['p']=abs(stiffness)*uz
    return out
