"""Finite-horizon affine bicycle LQR with curvature preview and MPC fallback."""
import math
import numpy as np
from .racing_mpc import RacingMPC,DynamicShootingMPC
from .vehicle_prediction import forecast
from .racing_mpc import MU,MASS,INERTIA,LF,LR,WHEELBASE,CSF,CSR,HEIGHT,steering_feedforward
_prediction_warmed=False

def warm_prediction():
    global _prediction_warmed
    if _prediction_warmed:return
    path=np.column_stack([np.linspace(0.,22.,221),np.zeros(221)])
    arc=path[:,0].copy();zero=np.zeros(221)
    forecast(path,arc,zero,zero,np.full(221,2.),np.zeros((41,5)),
        np.array([LR,0.,0.,2.,0.,0.,0.]),0.,2.,2.,.1,1.,0.,2.,np.zeros((1,6)),np.zeros(1),2.5)
    _prediction_warmed=True

class PreviewLQR:
    def __init__(self,lateral=5.,braking=4.,acceleration=4.755):
        self.lateral=float(lateral);self.braking=float(braking);self.acceleration=float(acceleration)
        self.steps=24;self.dt=.05;self.last_feasible=False
        self.full_reference=None;self.full_speeds=None
        self.last_command=0.;self.last_speed_command=0.;self.preview=.1
        self.gains=np.zeros((41,5));self.fallback=DynamicShootingMPC(lateral=lateral,braking=braking)
        self.mode='preview_lqr';self.preview_margin=float('nan');self.steering_rate=6.4
        warm_prediction()

    def solve(self,motion,steering,reference,speeds,tree):
        vx,vyrear,r=motion;v=max(.8,math.hypot(vx,vyrear+LR*r));beta=math.atan2(vyrear+LR*r,max(.1,vx))
        path=np.asarray(self.full_reference,float)
        if path.ndim!=2 or path.shape[1]!=2 or len(path)<30 or not np.isfinite(path).all():raise ValueError('Invalid preview reference')
        if self.full_speeds is None or np.shape(self.full_speeds)!=(len(path),) or not np.isfinite(self.full_speeds).all():raise ValueError('Invalid preview speeds')
        ds=np.linalg.norm(np.diff(path,axis=0),axis=1);arc=np.r_[0.,np.cumsum(ds)]
        tangent=np.gradient(path,axis=0);theta=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]));curve=np.gradient(theta)/np.maximum(np.linalg.norm(tangent,axis=1),.01)
        nearest=int(np.argmin(np.linalg.norm(path,axis=1)))
        ey=-path[nearest,1]*math.cos(theta[nearest])+path[nearest,0]*math.sin(theta[nearest])
        x=np.array([ey,-theta[nearest],beta,r,steering,self.last_command])
        horizon=30;dt=.05;station=arc[nearest];velocity=v
        Q=np.diag([4.,1.,.2,.1,.01,2.]);R=3.
        N=np.array([0.,0.,0.,0.,0.,-2.]);P=Q*4;linear=np.zeros(6)
        models=[]
        for j in range(horizon):
            k=float(np.interp(station,arc,curve));target=min(float(speeds.max()),float(np.interp(station,arc,self.full_speeds)))
            model_command=min(target,velocity+self.acceleration/4.755)
            gain=4.755 if model_command>velocity else 19.02
            a=float(np.clip(gain*(model_command-velocity),-9.51,min(9.51,9.51*7.319/max(velocity,.1))));sv=max(.8,velocity)
            gf=9.81*LR-a*HEIGHT;gr=9.81*LF+a*HEIGHT
            ab=-MU/(sv*WHEELBASE)*(CSR*gr+CSF*gf);ar=MU/(sv*sv*WHEELBASE)*(CSR*gr*LR-CSF*gf*LF)-1.;bd=MU/(sv*WHEELBASE)*CSF*gf
            rb=MU*MASS/(INERTIA*WHEELBASE)*(LR*CSR*gr-LF*CSF*gf);rr=-MU*MASS/(INERTIA*sv*WHEELBASE)*(LF*LF*CSF*gf+LR*LR*CSR*gr);rd=MU*MASS/(INERTIA*WHEELBASE)*LF*CSF*gf
            A=np.array([[0,sv,sv,-LR,0],[0,0,0,1,0],[0,0,ab,ar,bd],[0,0,rb,rr,rd],[0,0,0,0,-8.]])
            B=np.array([0.,0.,0.,0.,8.]);d=np.array([0.,-sv*k,0.,0.,0.])
            inverse=np.linalg.inv(np.eye(5)-.5*dt*A)
            Ad=np.zeros((6,6));Ad[:5,:5]=inverse@(np.eye(5)+.5*dt*A)
            Bd=np.zeros(6);Bd[:5]=inverse@(dt*B);Bd[5]=1.
            disturbance=np.zeros(6);disturbance[:5]=inverse@(dt*d)
            bff=(LR-sv*sv/(MU*9.81*CSR))*k;dff=float(steering_feedforward(k,sv))
            targetstate=np.array([0.,-bff+LR*k,bff,sv*k,dff,0.])
            models.append((Ad,Bd,disturbance,-Q@targetstate,-dff))
            station+=dt*velocity;velocity=max(.8,velocity+a*dt)
        policy=[]
        for A,B,d,q,rlin in reversed(models):
            g=float(R+B@P@B);cross=A.T@P@B+N
            gain=cross/g;ff=float(B@(P@d+linear)+rlin)/g
            policy.append((gain.copy(),ff))
            oldP=P;oldlinear=linear
            P=Q+A.T@oldP@A-np.outer(cross,cross)/g
            linear=q+A.T@(oldP@d+oldlinear)-cross*ff
        delta=float(np.clip(-gain@x-ff,-.4189,.4189))
        previous=self.last_command
        command=float(min(speeds[0],v+self.acceleration/4.755));last_speed_command=self.last_speed_command
        self.last_feasible=True;margin=1.
        policy=list(reversed(policy));Ks=np.array([q[0] for q in policy]);fs=np.array([q[1] for q in policy])
        z=np.array([LR,0.,steering,v,0.,r,beta]);chosen=float(np.clip(delta,previous-self.steering_rate*.04,previous+self.steering_rate*.04))
        traj=forecast(path,arc,theta,curve,self.full_speeds,self.gains,z,previous,last_speed_command,
            float(speeds.max()),self.preview,self.acceleration/4.755,chosen,command,Ks,fs,self.steering_rate)
        relative=tree.data[None,:,:]-traj[:,None,:2]
        cs=np.cos(traj[:,2])[:,None];sn=np.sin(traj[:,2])[:,None]
        xx=relative[:,:,0]*cs+relative[:,:,1]*sn;yy=-relative[:,:,0]*sn+relative[:,:,1]*cs
        dx=np.maximum(np.maximum(-.1249-xx,xx-.4551),0.);dy=np.maximum(abs(yy)-.155,0.)
        distance=np.sqrt(dx*dx+dy*dy);inside=(xx>=-.1249)&(xx<=.4551)&(abs(yy)<=.155);distance[inside]=-1.
        margin=float(distance.min());self.last_feasible=margin>=.05
        self.reference_cap=float(speeds[0]);self.acceleration_cap=v+self.acceleration/4.755
        self.preview_margin=margin;self.mode='preview_lqr'
        if not self.last_feasible:
            delta,command,margin,cost=self.fallback.solve(motion,steering,reference,speeds,tree)
            self.last_feasible=self.fallback.last_feasible;self.mode='dynamic_mpc_fallback'
        else:cost=float(ey*ey)
        self.last_speed_command=command;self.last_command=float(np.clip(delta,previous-self.steering_rate*.04,previous+self.steering_rate*.04))
        return delta,command,margin,cost

class PreviewRacingMPC(RacingMPC):
    def __init__(self,max_speed,horizon,lateral,braking,acceleration=4.755):
        super().__init__(max_speed,horizon,lateral,braking)
        self.solver=PreviewLQR(lateral,braking,acceleration)
    def step(self,scan,motion,reference,speed_reference,*args,**kwargs):
        distance=np.arange(0.,24.01,.10)
        self.solver.full_reference=reference(distance)
        self.solver.full_speeds=speed_reference(distance)
        steer,command,reason=super().step(scan,motion,reference,speed_reference,*args,**kwargs)
        self.solver.last_command=steer;self.solver.last_speed_command=command
        self.debug.update(tracking_algorithm=self.solver.mode,preview_margin_m=self.solver.preview_margin,
            preview_acceleration_limit=self.solver.acceleration)
        if reason=='dynamic_race_mpc':
            reason=self.solver.mode
            if self.solver.mode=='preview_lqr':self.debug.update(preview_acceleration_cap=self.solver.acceleration_cap,preview_reference_cap=self.solver.reference_cap)
        self.debug['reason']=reason
        return steer,command,reason

