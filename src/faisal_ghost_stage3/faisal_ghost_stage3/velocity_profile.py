"""Periodic, friction-aware velocity planning on an unchanged learned route.

No steering input is used to reduce speed. No map, simulator config or bundled
track data is read. Longitudinal calibration uses permitted odometry only.
"""
import json,math,os
from pathlib import Path
import numpy as np
from .practice_optimizer import speed_profile
from .speed_limits import VEHICLE_MAX_SPEED

def route_curvature(points):
    p=np.asarray(points,dtype=float)
    a=p-np.roll(p,2,axis=0);b=np.roll(p,-2,axis=0)-p
    return 2*(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(
        np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1),1e-8)

def plan_velocity(points,max_speed=11.,lateral=5.,acceleration=6.,braking=4.,
                  combined=8.,delay=.10):
    """Monotone cyclic forward/backward relaxation of v² with a friction ellipse.

    combined bounds lateral acceleration in the ellipse; acceleration/braking
    are the longitudinal semiaxes. They are operating budgets, not measured grip.
    Delay is applied ONCE as an anticipatory spatial shift before a final cyclic
    feasibility pass, avoiding a reaction delay compounded at every waypoint.
    """
    values=[max_speed,lateral,acceleration,braking,combined,delay]
    if not np.isfinite(values).all() or not (.5<=max_speed<=VEHICLE_MAX_SPEED and
       .5<=lateral<=14. and .5<=acceleration<=9.51 and .5<=braking<=9.51 and
       lateral<combined<=16. and 0.<=delay<=.4):
        raise ValueError('Invalid velocity-profile budgets')
    p=np.asarray(points,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<10 or not np.isfinite(p).all():
        raise ValueError('Invalid periodic route')
    duplicated=np.linalg.norm(p[0]-p[-1])<1e-8
    if duplicated:p=p[:-1]
    ds=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
    if np.any(ds<1e-5):raise ValueError('Repeated route samples')
    k=np.abs(route_curvature(p))
    corner=np.minimum(max_speed,np.sqrt(lateral/np.maximum(k,1e-8)))
    v=corner.copy()
    accel_cap=v.copy();brake_cap=v.copy();delay_cap=v.copy()
    def edge_ceiling(known_squared,k_known,k_unknown,coefficient):
        # Solve the unknown endpoint friction ellipse analytically in w=v².
        reserve=math.sqrt(max(0.,1.-(k_known*known_squared/combined)**2))
        fixed=known_squared+coefficient*reserve
        ratio=k_unknown/combined
        variable=(known_squared+coefficient*math.sqrt(max(0.,
            1.+ratio*ratio*(coefficient*coefficient-known_squared*known_squared))))/(1.+(coefficient*ratio)**2)
        return math.sqrt(max(0.,min(fixed,variable)))
    def relax(velocity):
        ac=velocity.copy();bc=velocity.copy()
        for iteration in range(32):
            old=velocity.copy()
            for i in range(len(p)-1,-1,-1):
                j=(i+1)%len(p)
                if velocity[i]>velocity[j]:
                    ceiling=edge_ceiling(velocity[j]**2,k[j],k[i],2*braking*ds[i])
                    velocity[i]=min(velocity[i],ceiling)
            bc=np.minimum(bc,velocity)
            for i in range(len(p)):
                j=(i+1)%len(p)
                if velocity[j]>velocity[i]:
                    power=min(acceleration,9.51*min(1.,7.319/max(velocity[i],velocity[j],.1)))
                    ceiling=edge_ceiling(velocity[i]**2,k[i],k[j],2*power*ds[i])
                    velocity[j]=min(velocity[j],ceiling)
            ac=np.minimum(ac,velocity)
            if float(np.max(old-velocity))<1e-8:return velocity,ac,bc,iteration+1
        return velocity,ac,bc,32
    v,accel_cap,brake_cap,sweeps=relax(v)
    pre_delay=v.copy()
    if delay:
        cumulative=np.r_[0.,np.cumsum(ds)]
        # Frozen source profile: only braking slopes shift upstream.
        future=np.interp((cumulative[:-1]+delay*v)%cumulative[-1],
                         cumulative,np.r_[v,v[0]])
        delay_cap=np.minimum(v,future)
        v,ac,bc,extra=relax(delay_cap.copy())
        accel_cap=np.minimum(accel_cap,ac);brake_cap=np.minimum(brake_cap,bc)
        sweeps+=extra
    else:delay_cap=v.copy()
    ay=k*v*v
    reserve=np.sqrt(np.maximum(0.,1.-(ay/combined)**2))
    edge_reserve=np.minimum(reserve,np.roll(reserve,-1))
    demand=(np.roll(v,-1)**2-v*v)/(2*ds)
    forward=np.minimum(acceleration,9.51*np.minimum(1.,7.319/np.maximum(v,.1)))*edge_reserve
    backward=braking*edge_reserve
    if (np.any(demand>forward+1e-6) or np.any(-demand>backward+1e-6)
        or np.any(ay>lateral+1e-6)):
        raise ValueError('Cyclic velocity constraints did not converge')
    legacy=speed_profile(p,max_speed,lateral,4.,braking)
    time_for=lambda speed:float(np.sum(2*ds/(speed+np.roll(speed,-1))))
    flags=[]
    for i in range(len(p)):
        active=[]
        if abs(v[i]-max_speed)<1e-5:active.append('global')
        if abs(ay[i]-lateral)<1e-4:active.append('lateral_curvature')
        if demand[i]<0 and -demand[i]>=backward[i]*.99:active.append('braking_friction')
        previous=(i-1)%len(p)
        if demand[previous]>0 and demand[previous]>=forward[previous]*.99:active.append('acceleration_power_friction')
        if delay_cap[i]<pre_delay[i]-1e-6 and v[i]<=delay_cap[i]+1e-5:active.append('actuator_delay')
        flags.append('|'.join(active) if active else 'propagated_envelope')
    data=dict(curvature=k,corner_cap=corner,acceleration_cap=accel_cap,
              constraint_flags=np.asarray(flags),pre_delay_velocity=pre_delay,
              braking_cap=brake_cap,delay_cap=delay_cap,legacy_velocity=legacy,
              lateral_accel=ay,edge_acceleration=demand)
    metadata=dict(profile_mode='optimized',lateral=lateral,acceleration=acceleration,
                  braking=braking,combined=combined,delay=delay,relaxation_sweeps=sweeps,
                  predicted_seconds=time_for(v),legacy_predicted_seconds=time_for(legacy),
                  max_constraint_residual=float(max(np.max(demand-forward),
                      np.max(-demand-backward),np.max(ay-lateral))))
    if duplicated:
        v=np.r_[v,v[0]]
        data={key:np.concatenate([value,value[:1]]) for key,value in data.items()}
    return v,data,metadata

class CapabilityEstimator:
    """Empirical lower envelope from normally driven, near-saturated straight segments.

    Observed lateral peaks are recorded but NEVER promoted to friction/grip
    estimates. Independent actuator delay cannot be identified reliably from
    this telemetry; delay remains a conservative user-configurable prior.
    """
    def __init__(self):
        self.accel=[];self.brake=[];self.previous=None;self.brake_demands=[]
        self.peak_lateral=0.;self.peak_slip=0.
        self.last_lateral=None;self.last_acceleration=None
    def observe(self,stamp,motion,previous_command):
        vx,vyrear,r=map(float,motion);vy=vyrear+.17145*r
        speed=math.hypot(vx,vy)
        if not np.isfinite([stamp,speed,vy,r,previous_command]).all():return
        if self.previous:
            t,pvx,pvy,pr,pspeed=self.previous;dt=stamp-t
            if .01<=dt<=.15:
                dv=(speed-pspeed)/dt
                ay=(vy-pvy)/dt+.5*(vx+pvx)*.5*(r+pr)
                self.last_lateral=float(ay);self.last_acceleration=float(dv)
                self.peak_lateral=max(self.peak_lateral,abs(ay))
                self.peak_slip=max(self.peak_slip,abs(math.atan2(vy,max(vx,.1))))
                if abs(ay)<1.5 and abs(r)<.25 and 1.5<pspeed<11.:
                    error=float(previous_command)-pspeed
                    power=9.51*min(1.,7.319/max(pspeed,.1))
                    if 4.755*error>.85*power and .5<dv<12.:
                        self.accel.append(dv);self.accel=self.accel[-256:]
                    # Reject transient/unsaturated intervals, including command delay.
                    demand=-19.02*error
                    self.brake_demands=(self.brake_demands+[demand])[-3:]
                    if len(self.brake_demands)==3 and min(self.brake_demands)>14. and -12.<dv<-.5:
                        self.brake.append(-dv);self.brake=self.brake[-256:]
                else:self.brake_demands=[]
        self.previous=(stamp,vx,vy,r,speed)
    def snapshot(self):
        result=dict(schema=2,accel_samples=len(self.accel),brake_samples=len(self.brake),
                    observed_peak_lateral=self.peak_lateral,observed_peak_slip=self.peak_slip,
                    grip_identified=False,delay_identified=False,
                    last_lateral=self.last_lateral,last_acceleration=self.last_acceleration)
        for name,values in [('accel',self.accel),('brake',self.brake)]:
            lower=float((.9*np.percentile(values,20)) if name=='brake' else .8*np.percentile(values,10)) if len(values)>=20 else None
            result[name+'_lower']=lower
            result[name+'_reliable']=lower is not None and .5<=lower<=9.51
        return result
    def effective(self,acceleration,braking):
        d=self.snapshot()
        if d['accel_reliable']:acceleration=min(acceleration,max(.5,d['accel_lower']))
        if d['brake_reliable']:braking=min(braking,max(.5,d['brake_lower']))
        return acceleration,braking
    def save(self,directory):
        if directory is None:return
        path=Path(directory)/'velocity_capabilities.json';tmp=path.with_suffix('.json.tmp')
        d=self.snapshot();d['accel_observations']=self.accel;d['brake_observations']=self.brake
        with tmp.open('w') as f:json.dump(d,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    def load(self,directory):
        if directory is None:return False
        try:
            path=Path(directory)/'velocity_capabilities.json'
            if path.stat().st_size>32000:return False
            d=json.loads(path.read_text())
            if d.get('schema') not in (1,2):return False
            acc=np.asarray(d.get('accel_observations',[]),dtype=float)
            dec=np.asarray(d.get('brake_observations',[]),dtype=float)
            for a in (acc,dec):
                if len(a)>256 or a.ndim!=1 or not np.isfinite(a).all() or np.any(a<=0) or np.any(a>12):return False
            self.accel=list(map(float,acc));self.brake=list(map(float,dec)) if d.get('schema')==2 else []
            return True
        except (OSError,ValueError,KeyError,TypeError):return False
