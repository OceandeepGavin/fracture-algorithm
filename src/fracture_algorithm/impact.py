"""SI, force-driven 3D impact dynamics; independent of image partition recipes.

Ordinary state-based linear peridynamic solid (LPS), irreversible stretch
failure, finite-mass sphere contact and explicit velocity Verlet integration.
See docs/IMPACT_DESIGN.md for constitutive equations and calibration.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import os
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ._impact_damping import damping_kick

try:
    if os.environ.get('FRACTURE_IMPACT_NUMPY')=='1': raise ImportError()
    from ._impact_kernels import elastic_kernel,failed_kernel,viscous_kernel
except ImportError:
    elastic_kernel=failed_kernel=None
    viscous_kernel=damping_kick


def _positive(name, value, allow_zero=False):
    if not np.isscalar(value) or not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(name+' must be finite and '+('nonnegative' if allow_zero else 'positive'))


def _vector(value, name):
    v=np.asarray(value,dtype=float)
    if v.shape!=(3,) or not np.isfinite(v).all():
        raise ValueError(name+' requires three finite SI coordinates')
    return v.copy()


@dataclass(frozen=True)
class Material:
    young_pa: float
    poisson: float
    mass_density_kg_m3: float
    critical_stretch: float
    compressive_critical_stretch: float = 1e6
    bond_viscosity_pa_s: float = 0.

    def __post_init__(self):
        for name in ('young_pa','mass_density_kg_m3','critical_stretch','compressive_critical_stretch'):
            _positive(name,getattr(self,name))
        _positive('bond_viscosity_pa_s',self.bond_viscosity_pa_s,True)
        if not np.isfinite(self.poisson) or not .25<=self.poisson<=.49:
            raise ValueError('LPS energy implementation requires 0.25 <= poisson <= 0.49')


@dataclass(frozen=True)
class DensityMaterial:
    """Explicit CT calibration, density in g/cm³, E in Pa.

    rho_cal = slope * (source_gray * gray_to_hu_scale + gray_to_hu_offset)
              + intercept. E = coefficient * rho_cal ** exponent.
    Physical inertial density is supplied separately, not inferred from BMD.
    """
    hu_to_density_slope: float
    hu_to_density_intercept: float
    modulus_coefficient_pa: float
    modulus_exponent: float
    mass_density_kg_m3: float
    critical_stretch: float
    poisson: float = .3
    gray_to_hu_scale: float = 1.
    gray_to_hu_offset: float = 0.
    compressive_critical_stretch: float = 1e6
    bond_viscosity_pa_s: float = 0.

    def __post_init__(self):
        for name in ('hu_to_density_slope','hu_to_density_intercept','gray_to_hu_scale','gray_to_hu_offset'):
            if not np.isfinite(getattr(self,name)): raise ValueError(name+' must be finite')
        if self.gray_to_hu_scale==0 or self.hu_to_density_slope<=0:
            raise ValueError('positive density slope and nonzero gray scale required')
        _positive('modulus_coefficient_pa',self.modulus_coefficient_pa)
        _positive('modulus_exponent',self.modulus_exponent)
        Material(self.modulus_coefficient_pa,self.poisson,self.mass_density_kg_m3,
                 self.critical_stretch,self.compressive_critical_stretch,self.bond_viscosity_pa_s)

    def evaluate(self,gray):
        rho=self.hu_to_density_slope*(np.asarray(gray)*self.gray_to_hu_scale+self.gray_to_hu_offset)+self.hu_to_density_intercept
        if not np.isfinite(rho).all() or (rho<=0).any():
            raise ValueError('CT calibration produced nonpositive/nonfinite bone density; supply correct calibration')
        E=self.modulus_coefficient_pa*rho**self.modulus_exponent
        if not np.isfinite(E).all(): raise ValueError('nonfinite density-derived modulus')
        return E,rho


@dataclass(frozen=True)
class SphereImpactor:
    mass_kg: float
    radius_m: float
    center_m: object
    velocity_m_s: object
    contact_stiffness_n_m: float

    def __post_init__(self):
        for name in ('mass_kg','radius_m','contact_stiffness_n_m'):
            _positive(name,getattr(self,name))
        object.__setattr__(self,'center_m',_vector(self.center_m,'center_m'))
        object.__setattr__(self,'velocity_m_s',_vector(self.velocity_m_s,'velocity_m_s'))


@dataclass(frozen=True)
class ImpactConfig:
    duration_s: float
    dt_scale: float = .3
    timestep_s: object = None
    record_every: int = 20
    self_contact_stiffness_n_m: object = None
    interface_critical_stretch: float = .2
    max_steps: int = 1000000

    def __post_init__(self):
        _positive('duration_s',self.duration_s); _positive('dt_scale',self.dt_scale)
        if self.dt_scale>1: raise ValueError('dt_scale must be <= 1')
        if self.timestep_s is not None: _positive('timestep_s',self.timestep_s)
        if self.self_contact_stiffness_n_m is not None:
            _positive('self_contact_stiffness_n_m',self.self_contact_stiffness_n_m)
        _positive('interface_critical_stretch',self.interface_critical_stretch)
        for name in ('record_every','max_steps'):
            if not isinstance(getattr(self,name),(int,np.integer)) or getattr(self,name)<1:
                raise ValueError(name+' must be a positive integer')


class ParticleModel:
    """Material point discretization. No implicit change of length or mass units.

    fixed may be an N-vector (all axes) or an N×3 mask (selected axes).
    Material 1 identifies bone, other positive IDs identify tissue.
    """
    def __init__(self,reference_m,volume_m3,material_ids,materials,*,horizon_m,
                 point_spacing_m,fixed=None,young_pa=None,critical_stretch=None,
                 compressive_critical_stretch=None):
        x=np.asarray(reference_m,float)
        if x.ndim!=2 or x.shape[1]!=3 or len(x)<2 or not np.isfinite(x).all():
            raise ValueError('at least two finite XYZ material points required')
        self.reference=x.copy(); n=len(x)
        self.volume=np.broadcast_to(np.asarray(volume_m3,float),(n,)).copy()
        if not np.isfinite(self.volume).all() or (self.volume<=0).any():
            raise ValueError('positive finite point volumes required')
        ids=np.asarray(material_ids)
        if ids.shape!=(n,) or not np.isin(ids,list(materials)).all() or (ids<=0).any():
            raise ValueError('positive material IDs must resolve in materials')
        if not all(isinstance(v,Material) for v in materials.values()):
            raise ValueError('materials must map IDs to Material')
        self.material_ids=ids.astype(int); self.materials=dict(materials)
        def field(name): return np.array([getattr(materials[int(k)],name) for k in ids],float)
        self.young=field('young_pa') if young_pa is None else np.asarray(young_pa,float).copy()
        if self.young.shape!=(n,) or not np.isfinite(self.young).all() or (self.young<=0).any():
            raise ValueError('positive finite per-point moduli required')
        nu=field('poisson'); self.bulk=self.young/(3*(1-2*nu)); self.shear=self.young/(2*(1+nu))
        self.mass=field('mass_density_kg_m3')*self.volume
        self.critical=field('critical_stretch') if critical_stretch is None else np.asarray(critical_stretch,float).copy()
        self.compressive=field('compressive_critical_stretch') if compressive_critical_stretch is None else np.asarray(compressive_critical_stretch,float).copy()
        for name,value in [('critical_stretch',self.critical),('compressive_critical_stretch',self.compressive)]:
            if value.shape!=(n,) or not np.isfinite(value).all() or (value<=0).any():
                raise ValueError(name+' requires positive finite per-point values')
        self.viscosity=field('bond_viscosity_pa_s')
        _positive('horizon_m',horizon_m); _positive('point_spacing_m',point_spacing_m)
        if horizon_m<point_spacing_m: raise ValueError('horizon must include nearest neighbors')
        self.horizon=float(horizon_m); self.spacing=float(point_spacing_m)
        self.fixed=np.zeros((n,3),bool)
        if fixed is not None:
            mask=np.asarray(fixed)
            if mask.shape==(n,): mask=np.repeat(mask[:,None],3,axis=1)
            if mask.shape!=(n,3) or not np.isin(mask,[0,1]).all(): raise ValueError('fixed requires N or Nx3 binary mask')
            self.fixed=mask.astype(bool).copy()
        pairs=cKDTree(x).query_pairs(self.horizon,output_type='ndarray')
        if not len(pairs): raise ValueError('no material bonds inside horizon')
        self.i,self.j=pairs.T
        self.rest=np.linalg.norm(x[self.j]-x[self.i],axis=1)
        if (self.rest<1e-15).any(): raise ValueError('duplicate material points')
        self.m=self._sum(self.rest**2*self.volume[self.j],self.rest**2*self.volume[self.i])
        if (self.m<=0).any(): raise ValueError('isolated material point: enlarge horizon or repair discretization')
        self.alive=np.ones(len(pairs),bool)
        self.source_indices=None; self.ct_info=None

    def _sum(self,a,b):
        return np.bincount(self.i,weights=a,minlength=len(self.mass))+np.bincount(self.j,weights=b,minlength=len(self.mass))

    def elastic(self,x,alive):
        if elastic_kernel is not None:
            return elastic_kernel(x,alive,self.i,self.j,self.rest,self.volume,self.m,self.bulk,self.shear)
        delta=x[self.j]-x[self.i]; r=np.linalg.norm(delta,axis=1)
        e=r-self.rest; active=alive.astype(float); i=self.i; j=self.j
        theta=3*self._sum(active*self.rest*e*self.volume[j],active*self.rest*e*self.volume[i])/self.m
        t_i=((3*self.bulk[i]-5*self.shear[i])*theta[i]*self.rest+15*self.shear[i]*e)/self.m[i]
        t_j=((3*self.bulk[j]-5*self.shear[j])*theta[j]*self.rest+15*self.shear[j]*e)/self.m[j]
        pair=active*(t_i+t_j)*self.volume[i]*self.volume[j]
        f=delta*(pair/np.maximum(r,1e-30))[:,None]
        force=np.column_stack([self._sum(f[:,k],-f[:,k]) for k in range(3)])
        e2=self._sum(active*e**2*self.volume[j],active*e**2*self.volume[i])
        W=(.5*self.bulk-5*self.shear/6)*theta**2+7.5*self.shear/self.m*e2
        return force,float(np.dot(W,self.volume))

    def break_bonds(self,x,alive,interface_critical_stretch=.2):
        if failed_kernel is not None:
            out,count=failed_kernel(x,alive,self.i,self.j,self.rest,self.critical,
                self.compressive,self.material_ids,interface_critical_stretch)
            if count==0: return alive,0.,0
            loss=float(self.elastic(x,alive)[1]-self.elastic(x,out)[1])
            if loss<0: return self._positive_release_breaks(x,alive,alive&~out)
            return out,loss,int(count)
        stretch=np.linalg.norm(x[self.j]-x[self.i],axis=1)/self.rest-1
        threshold=np.minimum(self.critical[self.i],self.critical[self.j])
        interface=self.material_ids[self.i]!=self.material_ids[self.j]
        threshold[interface]=interface_critical_stretch
        failed=alive&((stretch>threshold)|(stretch < -np.minimum(self.compressive[self.i],self.compressive[self.j])))
        if not failed.any(): return alive,0.,0
        out=alive.copy(); out[failed]=False
        loss=self.elastic(x,alive)[1]-self.elastic(x,out)[1]
        if loss<0: return self._positive_release_breaks(x,alive,failed)
        return out,float(loss),int(failed.sum())

    def _positive_release_breaks(self,x,alive,candidates):
        """Energy-admissible sequential damage if simultaneous stretch removal
        would increase elastic energy in a mixed compression/tension state.
        This is a constitutive energy release condition, not output filtering.
        """
        i=self.i;j=self.j;e=np.linalg.norm(x[j]-x[i],axis=1)-self.rest
        theta=3*self._sum(alive*self.rest*e*self.volume[j],alive*self.rest*e*self.volume[i])/self.m
        A=(.5*self.bulk-5*self.shear/6)*self.volume
        B=7.5*self.shear/self.m*self.volume
        out=alive.copy(); released=0.;count=0
        for bond in np.flatnonzero(candidates):
            a=i[bond];b=j[bond];ext=e[bond];r=self.rest[bond]
            da=3*r*ext*self.volume[b]/self.m[a];db=3*r*ext*self.volume[a]/self.m[b]
            loss=A[a]*(2*theta[a]*da-da*da)+A[b]*(2*theta[b]*db-db*db)
            loss+=ext*ext*(B[a]*self.volume[b]+B[b]*self.volume[a])
            if loss>=0:
                out[bond]=False;theta[a]-=da;theta[b]-=db;released+=loss;count+=1
        return out,float(released),count

    def fragments(self,alive):
        bone=self.material_ids==1
        edges=alive&bone[self.i]&bone[self.j]
        graph=coo_matrix((np.ones(edges.sum()),(self.i[edges],self.j[edges])),shape=(len(bone),len(bone)))
        _,labels=connected_components(graph,directed=False)
        ids=np.unique(labels[bone]); out=np.zeros(len(bone),np.int32)
        order=sorted(ids,key=lambda k:-self.volume[(labels==k)&bone].sum())
        for k,label in enumerate(order,1): out[(labels==label)&bone]=k
        return out

    def reference_stress(self,x,alive):
        """Symmetric peridynamic virial stress per reference point volume.

        This uses reference volume, not a reconstructed Cauchy volume near cracks.
        Contact and viscous contributions are not included in this elastic stress.
        """
        i=self.i;j=self.j;delta=x[j]-x[i];r=np.linalg.norm(delta,axis=1)
        e=r-self.rest; active=alive.astype(float)
        theta=3*self._sum(active*self.rest*e*self.volume[j],active*self.rest*e*self.volume[i])/self.m
        ti=((3*self.bulk[i]-5*self.shear[i])*theta[i]*self.rest+15*self.shear[i]*e)/self.m[i]
        tj=((3*self.bulk[j]-5*self.shear[j])*theta[j]*self.rest+15*self.shear[j]*e)/self.m[j]
        pair=active*(ti+tj)*self.volume[i]*self.volume[j]/np.maximum(r,1e-30)
        stress=np.empty((len(x),3,3))
        for a in range(3):
            for b in range(3):
                value=.5*pair*delta[:,a]*delta[:,b]
                stress[:,a,b]=self._sum(value,value)/self.volume
        return stress


def _self_contact(model,x,k,cache=None):
    """Current-coordinate neighbor search, including newly contacting fragments."""
    cutoff=.8*model.spacing
    if cache is None:
        pairs=cKDTree(x).query_pairs(cutoff,output_type='ndarray')
    else:
        skin=.4*model.spacing
        if 'x' not in cache or np.max(np.sum((x-cache['x'])**2,axis=1))>(.5*skin)**2:
            cache['pairs']=cKDTree(x).query_pairs(cutoff+skin,output_type='ndarray')
            cache['x']=x.copy()
        pairs=cache['pairs']
    force=np.zeros_like(x)
    if not len(pairs): return force,0.,0.
    i,j=pairs.T; d=x[j]-x[i]; dist=np.linalg.norm(d,axis=1)
    # Block representatives can be irregular. Contact must not preload a
    # stress-free reference geometry; unrelated later contacts retain cutoff.
    reference_distance=np.linalg.norm(model.reference[j]-model.reference[i],axis=1)
    pair_cutoff=np.minimum(cutoff,.9*reference_distance)
    active=dist<pair_cutoff
    if not active.any(): return force,0.,0.
    i=i[active];j=j[active];d=d[active];dist=dist[active];pair_cutoff=pair_cutoff[active]
    if (dist<1e-15).any(): raise FloatingPointError('coincident contact points; reduce timestep/contact penetration')
    overlap=pair_cutoff-dist
    f=d*(-k*overlap/dist)[:,None]
    for axis in range(3):
        force[:,axis]=np.bincount(i,weights=f[:,axis],minlength=len(x))-np.bincount(j,weights=f[:,axis],minlength=len(x))
    return force,float(.5*k*np.dot(overlap,overlap)),float(overlap.max())


def _sphere_contact(model,x,centers,impactors):
    force=np.zeros_like(x); reaction=np.zeros_like(centers); energy=0.; penetration=0.
    for k,imp in enumerate(impactors):
        d=x-centers[k]; dist=np.linalg.norm(d,axis=1)
        depth=imp.radius_m+.5*model.spacing-dist
        hit=depth>0
        if not hit.any(): continue
        if (dist[hit]<1e-15).any(): raise FloatingPointError('point at impactor center; invalid initial overlap or unstable step')
        # A fixed quadrature area factor keeps contact potential conservative.
        stiffness=imp.contact_stiffness_n_m*min(1.,model.spacing**2/(np.pi*imp.radius_m**2))
        f=stiffness*depth[hit,None]*d[hit]/dist[hit,None]
        force[hit]+=f; reaction[k]=-f.sum(0)
        energy+=.5*stiffness*float(np.dot(depth[hit],depth[hit]))
        penetration=max(penetration,float(depth[hit].max()))
    return force,reaction,energy,penetration


def _viscous(model,x,v,alive):
    i,j=model.i,model.j
    if not model.viscosity.any():
        return np.zeros_like(x),0.,np.zeros(len(i))
    eta=2*model.viscosity[i]*model.viscosity[j]/np.maximum(model.viscosity[i]+model.viscosity[j],1e-30)
    coeff=eta*model.volume[i]*model.volume[j]/(model.horizon**3*model.rest**2)*alive
    d=x[j]-x[i]; direction=d/np.maximum(np.linalg.norm(d,axis=1),1e-30)[:,None]
    speed=np.einsum('ij,ij->i',v[j]-v[i],direction)
    f=direction*(coeff*speed)[:,None]
    force=np.column_stack([model._sum(f[:,axis],-f[:,axis]) for axis in range(3)])
    return force,float(np.dot(coeff,speed**2)),coeff


def _timestep(model,impactors,config,contact_k):
    i,j=model.i,model.j
    c=(15*model.shear+3*np.abs(3*model.bulk-5*model.shear))/model.m
    pair=(c[i]+c[j])*model.volume[i]*model.volume[j]
    row=model._sum(pair,pair)+64*contact_k
    imp_bounds=[]
    for imp in impactors:
        k=imp.contact_stiffness_n_m*min(1.,model.spacing**2/(np.pi*imp.radius_m**2))
        row+=k
        imp_bounds.append(np.sqrt(imp.mass_kg/(k*len(model.mass))))
    dt=min([np.sqrt(model.mass/np.maximum(row,1e-30)).min()]+imp_bounds)
    _,_,cv=_viscous(model,model.reference,np.zeros_like(model.reference),model.alive)
    damping=model._sum(cv,cv)
    if (damping>0).any(): dt=min(dt,float(np.min(model.mass/np.maximum(damping,1e-30))))
    bound=config.dt_scale*dt
    if config.timestep_s is not None and config.timestep_s>bound*(1+1e-12):
        raise ValueError('timestep_s exceeds conservative explicit bound '+str(bound))
    return bound if config.timestep_s is None else config.timestep_s


def simulate_impact(model,impactors,config,*,initial_velocity_m_s=None):
    """Integrate actual contact/elastic forces. Always return numeric diagnostics.

    Output contains final point positions/velocities, irreversible bond state,
    bone fragment IDs, sampled trajectories, contact forces and energy budgets.
    Inputs are not mutated. No random fracture planes or manual piece motion.
    """
    if not isinstance(model,ParticleModel) or not isinstance(config,ImpactConfig):
        raise ValueError('ParticleModel and ImpactConfig required')
    impactors=list(impactors)
    if not all(isinstance(s,SphereImpactor) for s in impactors): raise ValueError('SphereImpactor list required')
    x=model.reference.copy(); v=np.zeros_like(x)
    if initial_velocity_m_s is not None:
        vi=np.asarray(initial_velocity_m_s,float)
        if vi.shape!=x.shape or not np.isfinite(vi).all(): raise ValueError('finite Nx3 initial velocities required')
        v=vi.copy()
    v[model.fixed]=0
    centers=np.array([p.center_m for p in impactors],float).reshape(-1,3)
    sv=np.array([p.velocity_m_s for p in impactors],float).reshape(-1,3)
    sm=np.array([p.mass_kg for p in impactors])
    contact_k=config.self_contact_stiffness_n_m
    if contact_k is None: contact_k=float(np.max(model.young)*model.spacing)
    dt_limit=_timestep(model,impactors,config,contact_k)
    steps=int(np.ceil(config.duration_s/dt_limit))
    if steps>config.max_steps: raise ValueError('required steps '+str(steps)+' exceed max_steps; increase budget explicitly')
    dt=config.duration_s/steps; alive=model.alive.copy()
    diss=0.; visc_diss=0.; broken=0; reaction_impulse=np.zeros(3)
    histories={k:[] for k in ('time_s','kinetic_j','elastic_j','contact_j','fracture_j','viscous_j','total_accounted_j','contact_force_n','support_force_n','max_penetration_m')}
    positions=[]; velocities=[]; sphere_positions=[]; sphere_velocities=[]; damage_frames=[]
    initial_degree=model._sum(np.ones(len(alive)),np.ones(len(alive)))
    max_penetration=0.
    contact_cache={}
    has_viscosity=bool(model.viscosity.any())
    _,_,viscous_coeff=_viscous(model,x,v,alive)
    def evaluate():
        elastic_f,U=model.elastic(x,alive)
        self_f,C,overlap=_self_contact(model,x,contact_k,contact_cache)
        sphere_f,sf,SC,depth=_sphere_contact(model,x,centers,impactors)
        return elastic_f+self_f+sphere_f,sf,U,C+SC,max(overlap,depth),0.
    force,sforce,U,C,pen,power=evaluate()
    P0=(model.mass[:,None]*v).sum(0)+(sm[:,None]*sv).sum(0)
    L0=np.cross(x,model.mass[:,None]*v).sum(0)+np.cross(centers,sm[:,None]*sv).sum(0)
    angular_reaction=np.zeros(3)
    def record(t):
        K=float(.5*np.sum(model.mass[:,None]*v*v)+.5*np.sum(sm[:,None]*sv*sv))
        support=np.where(model.fixed,-force,0.).sum(0)
        data=(t,K,U,C,diss,visc_diss,K+U+C+diss+visc_diss,sforce.copy(),support,pen)
        for name,value in zip(histories,data): histories[name].append(value)
        positions.append(x.copy()); velocities.append(v.copy())
        sphere_positions.append(centers.copy()); sphere_velocities.append(sv.copy())
        degree=model._sum(alive.astype(float),alive.astype(float))
        damage_frames.append(1-degree/np.maximum(initial_degree,1))
    record(0.)
    for step in range(1,steps+1):
        if has_viscosity:
            v,loss,impulse,angular=viscous_kernel(x,v,model.mass,model.fixed,model.i,model.j,
                viscous_coeff,alive,.5*dt,False)
            visc_diss+=loss;reaction_impulse+=impulse;angular_reaction+=angular
        support_old=np.where(model.fixed,-force,0.)
        support_angular_old=np.cross(x,support_old).sum(0)
        v+=.5*dt*force/model.mass[:,None]; v[model.fixed]=0
        if len(sm): sv+=.5*dt*sforce/sm[:,None]
        x+=dt*v; x[model.fixed]=model.reference[model.fixed]
        centers+=dt*sv
        alive,loss,count=model.break_bonds(x,alive,config.interface_critical_stretch)
        diss+=loss; broken+=count
        force,sforce,U,C,pen,power=evaluate()
        v+=.5*dt*force/model.mass[:,None]; v[model.fixed]=0
        if len(sm): sv+=.5*dt*sforce/sm[:,None]
        support_new=np.where(model.fixed,-force,0.)
        reaction_impulse+=.5*dt*(support_old+support_new).sum(0)
        angular_reaction+=.5*dt*(support_angular_old+np.cross(x,support_new).sum(0))
        if has_viscosity:
            v,loss,impulse,angular=viscous_kernel(x,v,model.mass,model.fixed,model.i,model.j,
                viscous_coeff,alive,.5*dt,True)
            visc_diss+=loss;reaction_impulse+=impulse;angular_reaction+=angular
        max_penetration=max(max_penetration,pen)
        if not np.isfinite(x).all() or not np.isfinite(v).all() or not np.isfinite(U+C):
            raise FloatingPointError('nonfinite impact integration at step '+str(step))
        if step%config.record_every==0 or step==steps: record(step*dt)
    histories={k:np.asarray(val) for k,val in histories.items()}
    P=(model.mass[:,None]*v).sum(0)+(sm[:,None]*sv).sum(0)
    L=np.cross(x,model.mass[:,None]*v).sum(0)+np.cross(centers,sm[:,None]*sv).sum(0)
    E0=histories['total_accounted_j'][0]
    denom=max(float(E0),1e-30)
    momentum_scale=max(float(np.linalg.norm(P0)),float(np.sum(np.linalg.norm(model.mass[:,None]*v,axis=1))),1e-30)
    e_res=float(np.max(np.abs(histories['total_accounted_j']-E0))/denom)
    p_res=float(np.linalg.norm(P-P0-reaction_impulse)/momentum_scale)
    a_res=float(np.linalg.norm(L-L0-angular_reaction))
    diagnostics=dict(timestep_s=dt,timestep_bound_s=dt_limit,steps=steps,
        relative_energy_residual=e_res,relative_momentum_residual=p_res,
        angular_momentum_residual_kg_m2_s=a_res,max_penetration_m=max_penetration,
        max_penetration_over_spacing=max_penetration/model.spacing,
        support_impulse_n_s=reaction_impulse.tolist(),initial_energy_j=float(E0),
        fracture_dissipation_j=diss,viscous_dissipation_j=visc_diss,
        point_count=len(x),bond_count=len(alive),broken_bonds=broken)
    fragments=model.fragments(alive)
    diagnostics['broken_bone_bonds']=int((~alive&(model.material_ids[model.i]==1)&(model.material_ids[model.j]==1)).sum())
    diagnostics['broken_interface_bonds']=int((~alive&(model.material_ids[model.i]!=model.material_ids[model.j])).sum())
    diagnostics['backend']='numba' if elastic_kernel is not None else 'numpy'
    score=float(np.exp(-min(700.,10*e_res+10*p_res+max_penetration/model.spacing)))
    return dict(position_m=x,velocity_m_s=v,alive_bonds=alive,fragment_ids=fragments,
        reference_virial_stress_pa=model.reference_stress(x,alive),
        fragment_kinematics=_fragment_motion(model,x,v,fragments),
        damage=damage_frames[-1],broken_bonds=broken,history=histories,
        positions_m=np.asarray(positions),velocities_m_s=np.asarray(velocities),
        damage_frames=np.asarray(damage_frames),impactor_positions_m=np.asarray(sphere_positions),
        impactor_velocities_m_s=np.asarray(sphere_velocities),diagnostics=diagnostics,
        confidence=dict(score=score,meaning='numerical consistency only; not calibrated fracture or clinical probability'),
        config=asdict(config),impactors=[dict(mass_kg=s.mass_kg,radius_m=s.radius_m,
            center_m=s.center_m.tolist(),velocity_m_s=s.velocity_m_s.tolist(),
            contact_stiffness_n_m=s.contact_stiffness_n_m) for s in impactors])


def _fragment_motion(model,x,v,labels):
    """Mass-weighted rigid fit and instantaneous angular velocity per component."""
    out={}
    for label in np.unique(labels[labels>0]):
        take=labels==label; mass=model.mass[take]; total=mass.sum()
        reference=model.reference[take]; position=x[take]; velocity=v[take]
        c0=np.sum(reference*mass[:,None],axis=0)/total
        c1=np.sum(position*mass[:,None],axis=0)/total
        mean_v=np.sum(velocity*mass[:,None],axis=0)/total
        r0=reference-c0; r1=position-c1
        U,_,Vt=np.linalg.svd((r0*mass[:,None]).T@r1)
        R=Vt.T@np.diag([1.,1.,np.linalg.det(Vt.T@U.T)])@U.T
        inertia=np.eye(3)*np.sum(mass*np.sum(r1*r1,axis=1))-(r1*mass[:,None]).T@r1
        angular_momentum=np.cross(r1,mass[:,None]*(velocity-mean_v)).sum(0)
        omega=np.linalg.pinv(inertia,rcond=1e-10)@angular_momentum
        fit=np.sqrt(np.sum(mass*np.sum((r0@R.T-r1)**2,axis=1))/total)
        out[str(int(label))]=dict(points=int(take.sum()),mass_kg=float(total),
            source_center_m=c0.tolist(),center_m=c1.tolist(),velocity_m_s=mean_v.tolist(),
            angular_velocity_rad_s=omega.tolist(),rotation_matrix=R.tolist(),
            rigid_fit_rms_m=float(fit),rotation_identifiable=bool(np.linalg.matrix_rank(r0)>=2))
    return out


def model_from_ct(gray,bone_mask,body_mask,affine,*,header_unit_to_m,bone_material,
                  tissue_material,stride=1,horizon_ratio=3.01,fixed_mask=None):
    """Sample aligned native XYZ CT into SI material points with explicit units.

    stride is a mechanical resolution parameter; volumes reflect sampled blocks.
    fixed_mask selects support locations on the native grid. Body includes bone.
    No automatic HU offset, BMD calibration or skin segmentation is assumed.
    """
    gray=np.asarray(gray,float); bone=np.asarray(bone_mask); body=np.asarray(body_mask)
    if gray.ndim!=3 or gray.shape!=bone.shape or gray.shape!=body.shape or not np.isfinite(gray).all():
        raise ValueError('aligned finite 3D native CT, bone and body arrays required')
    if not np.isin(bone,[0,1]).all() or not np.isin(body,[0,1]).all() or (bone.astype(bool)&~body.astype(bool)).any():
        raise ValueError('binary body must include bone')
    if not bone.any(): raise ValueError('nonempty bone mask required')
    if not isinstance(bone_material,DensityMaterial) or not isinstance(tissue_material,Material):
        raise ValueError('explicit DensityMaterial and tissue Material required')
    _positive('header_unit_to_m',header_unit_to_m); _positive('horizon_ratio',horizon_ratio)
    if not isinstance(stride,(int,np.integer)) or stride<1: raise ValueError('positive integer stride required')
    a=np.asarray(affine,float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]) or abs(np.linalg.det(a[:3,:3]))<1e-15:
        raise ValueError('nonsingular native affine required')
    axes=a[:3,:3]*header_unit_to_m
    gram=axes.T@axes
    if not np.allclose(gram,np.diag(np.diag(gram)),atol=1e-16,rtol=1e-5): raise ValueError('sheared grids unsupported')
    spacing=np.sqrt(np.diag(gram)); source=[]; vols=[]; ids=[]; values=[]
    # Block centers choose a real CT sample, majority material per block.
    # This is explicit coarsening, not a claim of native-resolution mechanics.
    for origin in np.ndindex(*tuple((np.array(gray.shape)+stride-1)//stride)):
        lo=np.array(origin)*stride; hi=np.minimum(lo+stride,gray.shape)
        sl=tuple(slice(int(l),int(h)) for l,h in zip(lo,hi))
        occupied=np.argwhere(body[sl])
        if not len(occupied): continue
        coords=occupied+lo
        b=bone[tuple(coords.T)].astype(bool)
        chosen=b if b.sum()>=len(coords)/2 else ~b
        options=coords[chosen]; center=(lo+hi-1)/2
        sample=options[np.argmin(np.sum((options-center)**2,axis=1))]
        source.append(sample); vols.append(len(coords)*abs(np.linalg.det(axes)))
        ids.append(1 if b.sum()>=len(coords)/2 else 2); values.append(gray[tuple(sample)])
    source=np.array(source,int); ids=np.array(ids); values=np.array(values)
    if not (ids==1).any(): raise ValueError('coarsening removed bone; reduce stride')
    x=source@axes.T+a[:3,3]*header_unit_to_m
    E=np.full(len(x),tissue_material.young_pa)
    E[ids==1],rho=bone_material.evaluate(values[ids==1])
    bone_base=Material(bone_material.modulus_coefficient_pa,bone_material.poisson,
        bone_material.mass_density_kg_m3,bone_material.critical_stretch,
        bone_material.compressive_critical_stretch,bone_material.bond_viscosity_pa_s)
    fixed=None
    if fixed_mask is not None:
        fm=np.asarray(fixed_mask)
        if fm.shape!=gray.shape or not np.isin(fm,[0,1]).all(): raise ValueError('aligned binary support mask required')
        fixed=fm[tuple(source.T)].astype(bool)
    model=ParticleModel(x,vols,ids,{1:bone_base,2:tissue_material},horizon_m=float(max(spacing)*stride*horizon_ratio),
        point_spacing_m=float(min(spacing)*stride),fixed=fixed,young_pa=E)
    model.source_indices=source
    model.ct_info=dict(shape=gray.shape,affine=a.copy(),header_unit_to_m=header_unit_to_m,
        gray=gray.copy(),source_gray=values,source_kind=np.where(bone,1,np.where(body,2,0)),bone_material=asdict(bone_material),
        tissue_material=asdict(tissue_material),stride=int(stride),bone_density_g_cm3=rho)
    return model


def render_impact_ct(model,result,*,frame=-1,air_gray=0.):
    """Forward-transport each CT voxel by its nearest same-material point motion.

    Trilinear splatting preserves the original gray field exactly at zero motion,
    including stride > 1. Coverage is exposed; no copied boundary slices/inpaint.
    """
    if model.ct_info is None: raise ValueError('CT-backed ParticleModel required')
    info=model.ct_info; shape=tuple(info['shape']); source_gray=info['gray']
    p=result['positions_m'][frame]; motion=p-model.reference
    native=np.indices(shape).reshape(3,-1).T
    a=info['affine']; scale=info['header_unit_to_m']; axes=a[:3,:3]*scale
    # Source tissue classification is saved below to prevent crossing interfaces.
    source_kind=info['source_kind'].ravel()
    displacement=np.zeros((len(native),3)); frag=np.zeros(len(native),int); damage=np.zeros(len(native))
    reference_world=native@axes.T+a[:3,3]*scale
    for kind in (1,2):
        select=np.flatnonzero(source_kind==kind); points=np.flatnonzero(model.material_ids==kind)
        if not len(select) or not len(points): continue
        _,near=cKDTree(model.reference[points]).query(reference_world[select]); point=points[near]
        displacement[select]=motion[point]
        frag[select]=result['fragment_ids'][point]
        damage[select]=result['damage_frames'][frame,point]
    return _transport_ct_fields(info,displacement.reshape(shape+(3,)),frag.reshape(shape),damage.reshape(shape),air_gray)


def _transport_ct_fields(info,displacement_m_xyz,fragment_ids,source_damage,air_gray):
    """Shared conservative source-voxel transport for nearest/image-guided fields."""
    shape=tuple(info['shape']);source_gray=info['gray'];a=info['affine']
    axes=a[:3,:3]*info['header_unit_to_m']
    native=np.indices(shape).reshape(3,-1).T;source_kind=info['source_kind'].ravel()
    displacement=np.asarray(displacement_m_xyz).reshape(-1,3)
    frag=np.asarray(fragment_ids).ravel();damage=np.asarray(source_damage).ravel()
    selected=source_kind>0; native=native[selected]; displacement=displacement[selected]
    frag=frag[selected]; damage=damage[selected]; values=source_gray.ravel()[selected]
    target=native+displacement@np.linalg.inv(axes).T
    base=np.floor(target).astype(int); fraction=target-base
    numer=np.zeros(shape); coverage=np.zeros(shape); bweight=np.zeros(shape); dmg=np.zeros(shape)
    labels=np.zeros(shape,np.int32); best=np.zeros(shape)
    source_is_bone=source_kind[selected]==1
    lost_weight=0.
    for corner in np.ndindex(2,2,2):
        corner=np.array(corner); idx=base+corner
        w=np.prod(np.where(corner,fraction,1-fraction),axis=1)
        valid=np.all((idx>=0)&(idx<np.array(shape)),axis=1)&(w>1e-15)
        lost_weight+=float(w[~np.all((idx>=0)&(idx<np.array(shape)),axis=1)].sum())
        ix=tuple(idx[valid].T); ww=w[valid]
        np.add.at(numer,ix,values[valid]*ww); np.add.at(coverage,ix,ww)
        np.add.at(bweight,ix,source_is_bone[valid]*ww); np.add.at(dmg,ix,damage[valid]*ww)
        # Bone label ownership uses largest contribution, not summing integer IDs.
        for q in np.flatnonzero(valid&source_is_bone):
            at=tuple(idx[q])
            if w[q]>best[at]: best[at]=w[q]; labels[at]=frag[q]
    out=np.where(info['source_kind']==0,source_gray,float(air_gray))
    np.divide(numer,coverage,out=out,where=coverage>1e-12)
    bone=(bweight>.5*coverage)&(coverage>1e-12); labels[~bone]=0
    return dict(gray=out.astype(np.float32),bone=bone,fragment=labels,
        damage=np.divide(dmg,coverage,out=np.zeros_like(dmg),where=coverage>1e-12),
        coverage=coverage,overlap_weight=np.maximum(coverage-1,0),affine=a.copy(),
        transport_diagnostics=dict(out_of_fov_source_weight=lost_weight,
            covered_voxels=int((coverage>1e-12).sum()),overfilled_voxels=int((coverage>1.05).sum()),
            rendering='forward material transport from dynamic solution; nearest material-point displacement, trilinear splat'))


def load_impact_model(ct_path,bone_mask_path,body_mask_path,*,header_unit_to_m,
                      bone_material,tissue_material,stride=1,horizon_ratio=3.01,
                      fixed_mask_path=None):
    """NIfTI loader with explicit units/calibration and strict grid alignment."""
    import hashlib
    import nibabel as nib
    ct=nib.load(str(ct_path));gray=ct.get_fdata(dtype=np.float32)
    def aligned(path):
        image=nib.load(str(path))
        if image.shape!=ct.shape or not np.allclose(image.affine,ct.affine,rtol=1e-6,atol=1e-5):
            raise ValueError('CT and mask grids must align: '+str(path))
        return image.get_fdata(dtype=np.float32)
    bone=aligned(bone_mask_path);body=aligned(body_mask_path)
    fixed=None if fixed_mask_path is None else aligned(fixed_mask_path)
    model=model_from_ct(gray,bone,body,ct.affine,header_unit_to_m=header_unit_to_m,
        bone_material=bone_material,tissue_material=tissue_material,stride=stride,
        horizon_ratio=horizon_ratio,fixed_mask=fixed)
    paths=dict(ct=ct_path,bone=bone_mask_path,body=body_mask_path)
    if fixed_mask_path is not None: paths['supports']=fixed_mask_path
    model.ct_info['source_sha256']={k:hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in paths.items()}
    return model


def save_impact_result(model,result,output_dir,*,render_ct=True,air_gray=0.):
    """Save full histories and material/discretization provenance, never overwrite."""
    root=Path(output_dir); root.mkdir(parents=True,exist_ok=False)
    arrays={k:v for k,v in result.items() if isinstance(v,np.ndarray)}
    arrays.update(reference_m=model.reference,point_volume_m3=model.volume,mass_kg=model.mass,
        material_ids=model.material_ids,young_pa=model.young,fixed=model.fixed,
        critical_stretch=model.critical,compressive_critical_stretch=model.compressive,
        bond_i=model.i,bond_j=model.j,bond_rest_m=model.rest)
    if model.source_indices is not None:arrays['source_indices']=model.source_indices
    if hasattr(model,'source_relative_density'):arrays['source_relative_density']=model.source_relative_density
    if model.ct_info is not None and 'relative_density_field' in model.ct_info:
        arrays['source_relative_density_field']=model.ct_info['relative_density_field']
    arrays.update({'history_'+k:v for k,v in result['history'].items()})
    np.savez_compressed(root/'dynamics.npz',**arrays)
    metadata={k:v for k,v in result.items() if not isinstance(v,np.ndarray) and k!='history'}
    from . import __version__
    metadata.update(software_version=__version__,model='ordinary_state_based_LPS',horizon_m=model.horizon,spacing_m=model.spacing,
        materials={str(k):asdict(v) for k,v in model.materials.items()})
    if model.ct_info is not None:
        info=model.ct_info
        metadata['ct']={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in info.items()
            if k not in ('gray','source_gray','source_kind','bone_density_g_cm3','relative_density_field')}
        if render_ct:
            if 'relative_density_field' in info:
                from .image_impact import render_image_guided_ct
                rendered=render_image_guided_ct(model,result,air_gray=air_gray)
            else:rendered=render_impact_ct(model,result,air_gray=air_gray)
            np.savez_compressed(root/'ct.npz',**{k:v for k,v in rendered.items() if isinstance(v,np.ndarray)})
            metadata['ct_transport']=rendered['transport_diagnostics']
    (root/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    return root
