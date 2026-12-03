"""Whole-lap alternating path / speed optimization from event-time sensors.

The nonconvex problem is solved locally with a fixed evaluation budget. "Global"
means the complete closed circuit, not a globally optimality certificate.
"""
import math,os,time,zipfile
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize,LinearConstraint
from scipy.spatial import cKDTree
from .practice_optimizer import contains,decode_cells,dense_path,OptimizedLap
from .core import LearnedLap
from .velocity_profile import route_curvature
from .racing_mpc import steering_feedforward

try:
    from numba import njit
    NUMBA_AVAILABLE=True
except ImportError:
    NUMBA_AVAILABLE=False
    def njit(*args,**kwargs):
        return lambda function:function

@njit(cache=False,nogil=True)
def _edge(q,known_k,unknown_k,C,combined):
    fixed=q+C*math.sqrt(max(0.,1.-(known_k*q/combined)**2))
    ratio=unknown_k/combined
    variable=(q+C*math.sqrt(max(0.,1.+ratio*ratio*(C*C-q*q))))/(1.+(C*ratio)**2)
    return math.sqrt(max(0.,min(fixed,variable)))

@njit(cache=False,nogil=True)
def _velocity_kernel(p,max_speed,lateral,acceleration,braking,combined,delay,caps):
    n=len(p);ds=np.empty(n);k=np.empty(n);v=np.empty(n)
    for i in range(n):
        j=(i+1)%n
        ds[i]=max(1e-6,math.sqrt(np.sum((p[j]-p[i])**2)))
        a=p[i]-p[(i-2)%n];b=p[(i+2)%n]-p[i]
        denominator=math.sqrt(np.sum(a*a)*np.sum(b*b)*np.sum((a+b)*(a+b)))
        k[i]=abs(2*(a[0]*b[1]-a[1]*b[0])/max(denominator,1e-8))
        v[i]=min(max_speed,caps[i],math.sqrt(lateral/max(k[i],1e-8)))
    for phase in range(2):
        for _ in range(24):
            change=0.
            for i in range(n-1,-1,-1):
                j=(i+1)%n
                if v[i]>v[j]:
                    ceiling=_edge(v[j]*v[j],k[j],k[i],2*braking*ds[i],combined)
                    old=v[i];v[i]=min(old,ceiling);change=max(change,old-v[i])
            for i in range(n):
                j=(i+1)%n
                if v[j]>v[i]:
                    power=min(acceleration,9.51*min(1.,7.319/max(v[i],v[j],.1)))
                    ceiling=_edge(v[i]*v[i],k[i],k[j],2*power*ds[i],combined)
                    old=v[j];v[j]=min(old,ceiling);change=max(change,old-v[j])
            if change<1e-8:break
        if phase==0 and delay>0:
            station=np.empty(n+1);station[0]=0.
            for i in range(n):station[i+1]=station[i]+ds[i]
            frozen=v.copy()
            for i in range(n):
                future=(station[i]+delay*frozen[i])%station[n]
                j=np.searchsorted(station,future)-1
                j=max(0,min(n-1,j))
                fraction=(future-station[j])/ds[j]
                future_v=(1-fraction)*frozen[j]+fraction*frozen[(j+1)%n]
                v[i]=min(v[i],future_v)
    lap_time=0.
    for i in range(n):lap_time+=2*ds[i]/max(v[i]+v[(i+1)%n],1e-6)
    return v,k,ds,lap_time


@njit(cache=False,nogil=True)
def velocity_kernel(p,max_speed,lateral,acceleration,braking,combined,delay,caps):
    v,k,ds,t=_velocity_kernel(p,max_speed,lateral,acceleration,braking,combined,delay,caps)
    n=len(p);signed=k.copy()
    for i in range(n):
        a=p[i]-p[(i-2)%n];b=p[(i+2)%n]-p[i]
        if a[0]*b[1]-a[1]*b[0]<0:signed[i]=-signed[i]
    L=.3302;lf=.15875;lr=.17145
    cf=1.0489*3.74*9.81*lr/L*4.718;cr=1.0489*3.74*9.81*lf/L*5.4562
    under=3.74/L*(lr/cf-lf/cr)
    for _ in range(24):
        delta=signed*(L+under*v*v);factor=np.ones(n);changed=False
        for i in range(n):
            j=(i+1)%n
            rate=abs(delta[j]-delta[i])*(v[i]+v[j])/(2*ds[i])
            if rate>1.400001:
                f=min(1.,math.sqrt(1.40/rate));factor[i]=min(factor[i],f);factor[j]=min(factor[j],f);changed=True
            if abs(delta[i])>.400001 and under>0:
                safe=math.sqrt(max(.01,(.40/max(abs(signed[i]),1e-8)-L)/under))
                factor[i]=min(factor[i],safe/v[i]);changed=True
        if not changed:break
        v,k,ds,t=_velocity_kernel(p,max_speed,lateral,acceleration,braking,combined,0.,v*factor)
    return v,k,ds,t

def periodic_resample(points,spacing=.18):
    p=np.asarray(points,float)
    # Refine arclength parametrization; no route data enters from outside sensors.
    for _ in range(2):p=dense_path(p,spacing)
    return p

def validate_profile(points,velocity,lateral,acceleration,braking,combined):
    p=np.asarray(points);v=np.asarray(velocity)
    if v.shape!=(len(p),) or len(p)<50 or not np.isfinite(p).all() or not np.isfinite(v).all() or np.any(v<=0):return False
    ds=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
    if np.any(ds<1e-6) or np.any(ds>1.):return False
    ay=np.abs(route_curvature(p))*v*v
    if np.any(ay>lateral+1e-5) or np.any(ay>=combined):return False
    reserve=np.sqrt(np.maximum(0.,1-(ay/combined)**2))
    reserve=np.minimum(reserve,np.roll(reserve,-1))
    demand=(np.roll(v,-1)**2-v*v)/(2*ds)
    power=np.minimum(acceleration,9.51*np.minimum(1.,7.319/np.maximum(v,np.roll(v,-1))))
    if np.any(demand>power*reserve+1e-4) or np.any(-demand>braking*reserve+1e-4):return False
    # Feasible dynamic feedforward and actuator command slew on the spatial path.
    delta=steering_feedforward(route_curvature(p),v)
    if np.max(abs(delta))>.40:return False
    dt=2*ds/(v+np.roll(v,-1))
    if np.max(abs(np.roll(delta,-1)-delta)/dt)>1.45:return False
    return True

class Corridor:
    def __init__(self,free,occupied):
        self.free=np.unique(np.asarray(free,dtype=np.uint64))
        self.occupied=np.unique(np.asarray(occupied,dtype=np.uint64))
        if len(self.free)<200 or len(self.occupied)<50:raise ValueError('Insufficient observed corridor')
        self.tree=cKDTree(decode_cells(self.occupied))
    def valid(self,p,spacing=.08):
        p=dense_path(p,spacing)
        tangent=np.roll(p,-1,axis=0)-np.roll(p,1,axis=0)
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
        centers=np.stack([p+o*tangent for o in (.02,.26)],axis=1)
        d,_=self.tree.query(centers.reshape(-1,2))
        angle=np.arange(12)*2*np.pi/12
        stencil=np.vstack([[0.,0.],.28*np.column_stack([np.cos(angle),np.sin(angle)])])
        footprint=centers[:,:,None,:]+stencil[None,None,:,:]
        safe=d.min()>=.34 and contains(self.free,footprint).all()
        return bool(safe),float(d.min()-.24)
    def bounds(self,reference):
        tangent=np.roll(reference,-2,axis=0)-np.roll(reference,2,axis=0)
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
        normal=np.column_stack([-tangent[:,1],tangent[:,0]])
        shifts=np.arange(-2.4,2.401,.05);zero=int(np.argmin(abs(shifts)))
        q=reference[:,None,:]+normal[:,None,:]*shifts[None,:,None]
        d,_=self.tree.query(q.reshape(-1,2))
        safe=contains(self.free,q)&(d.reshape(len(q),-1) >.36)
        low=np.zeros(len(reference));high=low.copy()
        for i in range(len(reference)):
            if not safe[i,zero]:continue
            a=b=zero
            while a>0 and safe[i,a-1]:a-=1
            while b+1<len(shifts) and safe[i,b+1]:b+=1
            low[i]=shifts[a];high[i]=shifts[b]
        return normal,low,high

def optimize_min_time(initial,free,occupied,max_speed=9.,lateral=5.25,acceleration=6.,
                      braking=4.,combined=8.,delay=.1,budget=3.,knots=128,rounds=3):
    started=time.perf_counter();corridor=Corridor(free,occupied)
    reference=periodic_resample(initial,.30)
    normal,low,high=corridor.bounds(reference)
    n=len(reference);knots=int(np.clip(knots,16,192))
    # Closed periodic cubic lateral basis. Offsets affect entry, apex and exit.
    position=np.linspace(0,n,knots+1)
    identity=np.vstack([np.eye(knots),np.eye(knots)[0]])
    basis=CubicSpline(position,identity,bc_type='periodic')(np.arange(n))
    coefficient=np.zeros(knots)
    # Compilation occurs in the background practice worker; never caches to disk.
    baseline_v,_,_,baseline_time=velocity_kernel(reference,max_speed,lateral,acceleration,braking,combined,delay,np.full(n,max_speed))
    compile_seconds=time.perf_counter()-started
    solve_start=time.perf_counter();evaluations=0
    best_search=[float('inf'),coefficient.copy()]
    def evaluate(c,penalty=True):
        nonlocal evaluations
        evaluations+=1
        offset=np.einsum('ij,j->i',basis,c,optimize=False)
        p=reference+normal*offset[:,None]
        v,k,ds,t=velocity_kernel(p,max_speed,lateral,acceleration,braking,combined,delay,np.full(n,max_speed))
        bounds_error=np.maximum(low-offset,0.)+np.maximum(offset-high,0.)
        # Smoothness regularizes only the numerical search; accepted objective is time.
        delta=steering_feedforward(route_curvature(p),v)
        rate=np.abs(np.roll(delta,-1)-delta)/np.maximum(2*ds/(v+np.roll(v,-1)),1e-5)
        steering_penalty=100.*float(np.sum(np.maximum(rate-1.40,0.)**2))+500.*float(np.sum(np.maximum(abs(delta)-.40,0.)**2))
        value=t+200.*float(bounds_error@bounds_error)+steering_penalty+.002*float(np.sum(np.diff(np.r_[c,c[0]])**2))
        if value<best_search[0]:best_search[:]=[value,c.copy()]
        return value,p,v,float(t)
    best_points=periodic_resample(initial);best_v,_,_,best_time=velocity_kernel(best_points,max_speed,lateral,acceleration,braking,combined,delay,np.full(len(best_points),max_speed))
    initial_time=best_time;accepted=0;rejected=dict(bounds=0,time=0,corridor=0,dynamics=0)
    # Alternate the complete lap's shape and its physically feasible velocity.
    for iteration in range(int(rounds)):
        if time.perf_counter()-solve_start>budget:break
        def objective(c):
            if time.perf_counter()-solve_start>budget:raise TimeoutError('trajectory budget')
            return evaluate(c)[0]
        # SciPy's finite differences see a fast Numba complete-lap velocity solve.
        try:
            result=minimize(objective,coefficient,method='SLSQP',
                bounds=[(-1.,1.)]*knots,constraints=[LinearConstraint(basis,low,high)],options={'maxiter':15,'ftol':1e-5,'eps':.002})
            candidate=result.x
        except TimeoutError:
            candidate=best_search[1].copy()
        # Dense acceptance checks are independent of the surrogate/penalty.
        for scale in (1.,.75,.5,.25):
            trial=coefficient+scale*(candidate-coefficient)
            offset=np.einsum('ij,j->i',basis,trial,optimize=False)
            if np.any(offset<low-1e-6) or np.any(offset>high+1e-6):rejected['bounds']+=1;continue
            p=periodic_resample(reference+normal*offset[:,None])
            v,_,_,predicted=velocity_kernel(p,max_speed,lateral,acceleration,braking,combined,delay,np.full(len(p),max_speed))
            if predicted>=best_time-.01:rejected['time']+=1;continue
            valid,margin=corridor.valid(p)
            if not valid:rejected['corridor']+=1;continue
            if not validate_profile(p,v,lateral,acceleration,braking,combined):rejected['dynamics']+=1;continue
            coefficient=trial;best_points=p;best_v=v;best_time=float(predicted);accepted+=1
            break
    valid,margin=corridor.valid(best_points)
    if not valid or not validate_profile(best_points,best_v,lateral,acceleration,braking,combined):
        raise ValueError('No footprint/steering-feasible minimum-time candidate')
    return dict(points=best_points,speed=best_v,
        predicted_seconds=best_time,original_predicted_seconds=float(initial_time),
        operating_budgets=dict(max_speed=max_speed,lateral=lateral,acceleration=acceleration,braking=braking,combined=combined,delay=delay),
        path_length=float(np.linalg.norm(np.roll(best_points,-1,axis=0)-best_points,axis=1).sum()),
        original_length=float(np.linalg.norm(np.roll(initial,-1,axis=0)-initial,axis=1).sum()),
        min_body_margin=margin,accepted_rounds=accepted,evaluations=evaluations,
        search_seconds=time.perf_counter()-solve_start,compile_and_setup_seconds=compile_seconds,
        rejected=rejected,mean_left_space=float(high.mean()),mean_right_space=float(-low.mean()),
        max_offset=float(np.max(abs(np.einsum('ij,j->i',basis,coefficient,optimize=False)))),backend='numba' if NUMBA_AVAILABLE else 'python')

class MinTimeLap:
    optimized=True
    min_time=True
    def __init__(self,points,speed,metadata=None):
        p=np.asarray(points,float);v=np.asarray(speed,float)
        if p.ndim!=2 or p.shape[1]!=2 or not 50<=len(p)<=12000 or v.shape!=(len(p),):raise ValueError('Bad minimum-time data')
        if not np.isfinite(p).all() or not np.isfinite(v).all() or np.any(v<=0) or np.any(v>20):raise ValueError('Nonfinite minimum-time plan')
        self.points=p.copy();self.velocity=v.copy();self.nominal_velocity=v.copy();self.sector_caps=v.copy()
        self.edge=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
        if self.edge.max()>1 or self.edge.min()<1e-5 or self.edge.sum()<20:raise ValueError('Invalid closed minimum-time route')
        self.arc=np.r_[0.,np.cumsum(self.edge)]
        self.length=float(self.arc[-1]);self.ds=self.length/len(p)
        self.curvature=route_curvature(p);self.tree=cKDTree(p);self.index=None
        self.braking=4.;self.metadata=metadata or {};self.station=None;self.command_feedforward=True;self._command_key=None
    def sample(self,distances,index,velocity=False):
        origin=self.station if self.station is not None and index==self.index else self.arc[index]
        station=(origin+np.asarray(distances))%self.length
        if velocity:
            physical=np.minimum(self.velocity,self.sector_caps)
            return np.interp(station,self.arc,np.r_[physical,physical[0]])
        closed=np.vstack([self.points,self.points[0]])
        return np.column_stack([np.interp(station,self.arc,closed[:,i]) for i in range(2)])
    def command_sample(self,distances,index):
        if not self.command_feedforward:return self.sample(distances,index,True)
        physical=np.minimum(self.velocity,self.sector_caps)
        acceleration=(np.roll(physical,-1)**2-np.roll(physical,1)**2)/(2*(self.edge+np.roll(self.edge,1)))
        servo=np.where(acceleration>=0.,4.755,19.02)
        command=np.clip(physical+acceleration/servo,0.,20.)
        origin=self.station if self.station is not None and index==self.index else self.arc[index]
        station=(origin+np.asarray(distances))%self.length
        return np.interp(station,self.arc,np.r_[command,command[0]])

    def guide(self,pose,speed):
        # Project onto a segment, rather than quantizing the origin to a waypoint.
        # This removes reference jumps as rear-axle motion crosses sample midpoints.
        LearnedLap.guide(self,pose,speed)
        xy=np.asarray(pose[:2]);segments=(self.index+np.arange(-2,3))%len(self.points)
        start=self.points[segments];vector=self.points[(segments+1)%len(self.points)]-start
        fraction=np.clip(np.einsum('ij,ij->i',xy-start,vector)/np.maximum(np.sum(vector*vector,axis=1),1e-12),0.,1.)
        closest=start+fraction[:,None]*vector
        winner=int(np.argmin(np.sum((closest-xy)**2,axis=1)))
        self.index=int(segments[winner]);self.station=float((self.arc[self.index]+fraction[winner]*self.edge[self.index])%self.length)
        error=float(np.linalg.norm(closest[winner]-xy))
        target=self.sample(np.array([float(np.clip(.9+.30*speed,1.,3.))]),self.index)[0]-xy
        lateral=-math.sin(pose[2])*target[0]+math.cos(pose[2])*target[1]
        steer=math.atan(.33*2*lateral/max(float(target@target),.25))
        distance=np.arange(0,min(self.length,speed*speed/(2*self.braking)+5),.15)
        cap=np.sqrt(self.command_sample(distance,self.index)**2+2*self.braking*distance).min()
        return float(np.clip(steer,-.4189,.4189)),float(cap),error

def save_plan(directory,name,result,validated=False,lap_seconds=None):
    if directory is None:return
    path=Path(directory)/name;tmp=path.with_suffix('.npz.tmp')
    metadata={k:v for k,v in result.items() if k not in ('points','speed','nominal_speed')}
    import json
    with tmp.open('wb') as f:
        np.savez_compressed(f,schema=3,points=result['points'],speed=result['speed'],
            nominal_speed=result.get('nominal_speed',result['speed']),metadata=json.dumps(metadata),validated=bool(validated),
            lap_seconds=float(lap_seconds) if lap_seconds is not None else -1.)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def load_plan(directory,max_speed=9.,validated_only=True):
    if directory is None:return None
    try:
        path=Path(directory)/'validated_min_time.npz'
        if path.stat().st_size>2_000_000:return None
        with zipfile.ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist())>4_000_000:return None
        with np.load(path,allow_pickle=False) as d:
            if int(d['schema'])!=3 or (validated_only and not bool(d['validated'])):return None
            import json
            metadata=json.loads(str(d['metadata']))
            if not isinstance(metadata,dict):return None
            line=MinTimeLap(d['points'],d['speed'],metadata)
            if not validate_profile(line.points,line.velocity,14.,9.51,9.51,16.):return None
            line.velocity=np.minimum(line.velocity,max_speed);line.sector_caps=line.velocity.copy()
            line.nominal_velocity=np.minimum(d['nominal_speed'],max_speed) if 'nominal_speed' in d else line.velocity.copy()
            if line.nominal_velocity.shape!=line.velocity.shape or not np.isfinite(line.nominal_velocity).all() or np.any(line.nominal_velocity<=0) or np.any(line.nominal_velocity>20):return None
        return line
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):return None

class PracticeRacing:
    """Bounded optimization/refinement/persistence independent of ROS callbacks."""
    def __init__(self,directory,write_allowed,max_speed,budgets,budget=3.):
        from concurrent.futures import ThreadPoolExecutor
        self.directory=Path(directory) if directory is not None else None
        self.write_allowed=bool(write_allowed)
        self.max_speed=max_speed;self.budgets=dict(budgets);self.budget=budget
        self.executor=ThreadPoolExecutor(max_workers=2,thread_name_prefix='ghost-mintime')
        self.future=None;self.refresh=None;self.refresh_line=None
        self.save_future=None;self.status='idle';self.generation=0;self.best_lap=float('inf')
        self.last_result=None;self.geometry_lap=-1;self.refinement_requested=False
    def request(self,points,free,occupied):
        if self.future is not None and not self.future.done():return False
        points=np.asarray(points).copy();free=np.asarray(free).copy();occupied=np.asarray(occupied).copy()
        def work():
            result=optimize_min_time(points,free,occupied,max_speed=self.max_speed,**self.budgets,budget=self.budget)
            if self.write_allowed:save_plan(self.directory,'candidate_min_time.npz',result,False)
            return result
        self.future=self.executor.submit(work);self.status='optimizing'
        return True
    def poll(self):
        if self.future is None or not self.future.done():return None
        future=self.future;self.future=None
        try:
            result=future.result()
            if result['accepted_rounds']<1:
                self.status='kept_previous_no_time_improvement';return None
            self.last_result=result;self.generation+=1;self.status='candidate_ready'
            return result
        except (ValueError,RuntimeError,MemoryError,OSError) as exc:
            self.status='kept_previous: '+str(exc);return None
    def request_refresh(self,line,caps):
        if self.refresh is not None and not self.refresh.done():return
        self.refresh_line=line
        self.refresh=self.executor.submit(velocity_kernel,line.points.copy(),self.max_speed,
            self.budgets['lateral'],self.budgets['acceleration'],self.budgets['braking'],
            self.budgets['combined'],0.,np.asarray(caps).copy())
    def poll_refresh(self,current):
        if self.refresh is None or not self.refresh.done():return
        future=self.refresh;line=self.refresh_line;self.refresh=None
        try:
            velocity,_,_,_=future.result()
            if line is current and validate_profile(line.points,velocity,self.budgets['lateral'],
                self.budgets['acceleration'],self.budgets['braking'],self.budgets['combined']):
                current.velocity=velocity
        except (ValueError,RuntimeError,MemoryError):pass
    def validated(self,line,sectors,lap_seconds):
        if not self.write_allowed or lap_seconds>=self.best_lap:return
        if self.save_future is not None and not self.save_future.done():return
        from copy import copy
        snapshot=copy(sectors)
        for key,value in vars(sectors).items():
            if isinstance(value,np.ndarray):setattr(snapshot,key,value.copy())
        result=dict(line.metadata)
        result.update(points=line.points.copy(),speed=line.velocity.copy(),nominal_speed=line.nominal_velocity.copy())
        caps=sectors.caps(line.points,line.nominal_velocity,True) if sectors.adaptation_enabled else np.minimum(line.velocity,line.nominal_velocity).copy()
        directory=self.directory;budgets=dict(self.budgets);maximum=self.max_speed
        def save():
            velocity,_,_,predicted=velocity_kernel(result['points'],maximum,budgets['lateral'],
                budgets['acceleration'],budgets['braking'],budgets['combined'],0.,caps)
            if not validate_profile(result['points'],velocity,budgets['lateral'],budgets['acceleration'],budgets['braking'],budgets['combined']):return
            result['speed']=velocity;result['predicted_seconds']=float(predicted)
            result['validation']='clean_complete_geometry_lap_with_conservative_sector_caps' if snapshot.adaptation_enabled else 'clean_complete_geometry_lap_with_driven_speed_envelope'
            save_plan(directory,'validated_min_time.npz',result,True,lap_seconds)
            snapshot.save(directory)
            self.best_lap=float(lap_seconds);self.status='validated_plan_saved'
        self.save_future=self.executor.submit(save)
    def close(self):
        self.executor.shutdown(wait=False,cancel_futures=False)
