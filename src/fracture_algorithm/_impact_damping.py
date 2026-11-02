"""Exact pairwise axial viscous kicks, composed symmetrically around Verlet."""
import numpy as np


def damping_kick(x,v,mass,fixed,i,j,coeff,alive,duration,reverse):
    v=v.copy();reaction=np.zeros(3);angular=np.zeros(3);loss=0.
    nb=len(i)
    for index in range(nb):
        b=nb-1-index if reverse else index
        if not alive[b] or coeff[b]==0: continue
        a=i[b];c=j[b];d=x[c]-x[a];length=np.sqrt(np.dot(d,d))
        if length<1e-30: continue
        normal=d/length;speed=np.dot(v[c]-v[a],normal);inverse=0.
        for axis in range(3):
            if not fixed[a,axis]: inverse+=normal[axis]**2/mass[a]
            if not fixed[c,axis]: inverse+=normal[axis]**2/mass[c]
        if inverse==0: continue
        decay=np.exp(-coeff[b]*inverse*duration)
        impulse=speed*(1-decay)/inverse
        loss+=.5*speed*speed*(1-decay*decay)/inverse
        ra=np.zeros(3);rc=np.zeros(3)
        for axis in range(3):
            value=normal[axis]*impulse
            if fixed[a,axis]: ra[axis]=-value
            else: v[a,axis]+=value/mass[a]
            if fixed[c,axis]: rc[axis]=value
            else: v[c,axis]-=value/mass[c]
        reaction+=ra+rc
        angular+=np.cross(x[a],ra)+np.cross(x[c],rc)
    return v,loss,reaction,angular
