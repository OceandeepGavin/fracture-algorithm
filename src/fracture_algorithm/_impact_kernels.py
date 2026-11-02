"""Optional Numba acceleration of the same LPS equations; no alternate physics."""
import numpy as np
from numba import njit
from ._impact_damping import damping_kick

viscous_kernel=njit(cache=True)(damping_kick)


@njit(cache=True)
def elastic_kernel(x,alive,i,j,rest,volume,weighted_volume,bulk,shear):
    n=len(x); nb=len(i); extension=np.empty(nb); length=np.empty(nb)
    theta=np.zeros(n); sq=np.zeros(n); force=np.zeros_like(x)
    for b in range(nb):
        ii=i[b]; jj=j[b]
        r=0.
        for axis in range(3): r+=(x[jj,axis]-x[ii,axis])**2
        r=np.sqrt(r); length[b]=r; e=r-rest[b]; extension[b]=e
        if alive[b]:
            theta[ii]+=rest[b]*e*volume[jj]
            theta[jj]+=rest[b]*e*volume[ii]
            sq[ii]+=e*e*volume[jj]; sq[jj]+=e*e*volume[ii]
    energy=0.
    for p in range(n):
        theta[p]*=3/weighted_volume[p]
        energy+=((.5*bulk[p]-5*shear[p]/6)*theta[p]**2+7.5*shear[p]/weighted_volume[p]*sq[p])*volume[p]
    for b in range(nb):
        if not alive[b]: continue
        ii=i[b]; jj=j[b]; e=extension[b]; r0=rest[b]
        ti=((3*bulk[ii]-5*shear[ii])*theta[ii]*r0+15*shear[ii]*e)/weighted_volume[ii]
        tj=((3*bulk[jj]-5*shear[jj])*theta[jj]*r0+15*shear[jj]*e)/weighted_volume[jj]
        f=(ti+tj)*volume[ii]*volume[jj]/max(length[b],1e-30)
        for axis in range(3):
            value=f*(x[jj,axis]-x[ii,axis]); force[ii,axis]+=value; force[jj,axis]-=value
    return force,energy


@njit(cache=True)
def failed_kernel(x,alive,i,j,rest,critical,compressive,material_ids,interface):
    out=alive.copy(); count=0
    for b in range(len(i)):
        if not alive[b]: continue
        ii=i[b]; jj=j[b]; r=0.
        for axis in range(3): r+=(x[jj,axis]-x[ii,axis])**2
        stretch=np.sqrt(r)/rest[b]-1
        threshold=min(critical[ii],critical[jj])
        if material_ids[ii]!=material_ids[jj]: threshold=interface
        if stretch>threshold or stretch < -min(compressive[ii],compressive[jj]):
            out[b]=False; count+=1
    return out,count
