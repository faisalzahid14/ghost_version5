"""Dynamic shooting MPC for a route learned from event-time sensors only.

Model constants describe the public nominal F1TENTH vehicle, not a track. No
simulator configuration is read. Lateral velocity, yaw rate and pose are measured
through odometry. Steering servo state is estimated from previous commands.
"""
import math
import time

import numpy as np
from scipy.spatial import cKDTree

from .core import LIDAR_OFFSET,MAX_STEER
from .speed_limits import DEFAULT_MAX_SPEED,VEHICLE_MAX_SPEED,validate_max_speed


LF,LR,MASS,INERTIA,HEIGHT=.15875,.17145,3.74,.04712,.074
WHEELBASE=LF+LR
MU,CSF,CSR=1.0489,4.718,5.4562


def steering_feedforward(curvature,speed):
    cf=MU*MASS*9.81*LR/WHEELBASE*CSF
    cr=MU*MASS*9.81*LF/WHEELBASE*CSR
    understeer=MASS/WHEELBASE*(LR/cf-LF/cr)
    return np.clip(np.asarray(curvature)*(WHEELBASE+understeer*np.asarray(speed)**2),-MAX_STEER,MAX_STEER)


class DynamicShootingMPC:
    def __init__(self,horizon=1.2,samples=32,lateral=5.,braking=4.):
        if not np.isfinite([horizon,lateral,braking]).all() or lateral<=0 or braking<=0:raise ValueError('Invalid dynamic MPC settings')
        self.horizon=float(np.clip(horizon,.6,1.5))
        self.steps=int(round(self.horizon/.05))
        self.dt=self.horizon/self.steps
        self.samples=int(np.clip(samples,16,64))
        self.lateral=float(lateral)
        self.braking=float(braking)
        self.rng=np.random.default_rng(41)
        self.warm=None
        self.steering_rate=6.4
        self.last_feasible=False

    def solve(self,motion,steering,reference,speeds,tree):
        vx,vy_rear,yaw_rate=motion
        vy=vy_rear+LR*yaw_rate
        initial_speed=math.hypot(vx,vy)
        initial_beta=math.atan2(vy,max(vx,.1))
        tangents=np.gradient(reference,axis=0)
        heading=np.unwrap(np.arctan2(tangents[:,1],tangents[:,0]))
        segment=np.maximum(np.linalg.norm(tangents,axis=1),.05)
        curvature=np.gradient(heading)/segment
        feed=steering_feedforward(curvature,np.minimum(speeds,max(initial_speed,2.)+2.))
        # Invert the nominal steering-servo lag for the initial shooting seed.
        feed=np.clip(feed+.125*np.gradient(feed)/self.dt,-MAX_STEER,MAX_STEER)
        lookahead=max(1.3,1.+.4*initial_speed)
        goal=reference[int(np.argmin(np.abs(np.linalg.norm(reference,axis=1)-lookahead)))]
        pp_curvature=2*goal[1]/max(float(goal@goal),.5)
        pp=float(steering_feedforward(pp_curvature,initial_speed))
        feed=np.clip(feed+(pp-feed[0])*np.exp(-np.arange(self.steps)*self.dt/.35),-MAX_STEER,MAX_STEER)
        blocks=np.minimum(np.arange(self.steps)*4//self.steps,3)
        nominal=np.column_stack([[np.median(feed[blocks==i]) for i in range(4)],
                                 [np.median(speeds[blocks==i]) for i in range(4)]])
        mean=nominal.copy() if self.warm is None else .25*self.warm+.75*nominal
        sigma=np.tile([.035,.8],(4,1))
        ref_tree=cKDTree(np.vstack([[0.,0.],reference]))
        best_cost=float('inf');best=nominal.copy();best_margin=-1.
        current_distance,_=tree.query([[.02,0.],[.26,0.]])
        initial_margin=max(.025,min(.06,float(current_distance.min()-.24)-.01))
        required_margin=initial_margin+(.06-initial_margin)*np.minimum(1.,(np.arange(1,self.steps+1)*self.dt)/.5)
        for _ in range(2):
            controls=mean[None,:,:]+self.rng.standard_normal((self.samples,4,2))*sigma
            controls[0],controls[1]=nominal,mean
            controls[:,:,0]=np.clip(controls[:,:,0],-MAX_STEER,MAX_STEER)
            controls[:,:,1]=np.clip(controls[:,:,1],0,min(VEHICLE_MAX_SPEED,float(speeds.max())))
            x=np.full(self.samples,LR);y=np.zeros(self.samples);yaw=np.zeros(self.samples)
            v=np.full(self.samples,initial_speed);beta=np.full(self.samples,initial_beta)
            rate=np.full(self.samples,yaw_rate);delta=np.full(self.samples,steering)
            trajectory=np.empty((self.samples,self.steps,4))
            cost=np.zeros(self.samples);invalid=np.zeros(self.samples,dtype=bool)
            previous=np.full(self.samples,steering)
            for j in range(self.steps):
                u=controls[:,blocks[j],:]
                desired=np.clip(u[:,0],previous-self.steering_rate*self.dt,previous+self.steering_rate*self.dt)
                cost+=8*(desired-previous)**2
                previous=desired
                for _ in range(2):
                    dt=self.dt/2
                    gain=np.where(v>0,np.where(u[:,1]>v,4.755,19.02),.951)
                    acceleration=np.clip(gain*(u[:,1]-v),-9.51,np.minimum(9.51,9.51*7.319/np.maximum(v,.1)))
                    delta+=np.clip((1-np.exp(-8*dt))*(desired-delta),-3.2*dt,3.2*dt)
                    safe_v=np.maximum(v,2.5)
                    front_load=9.81*LR-acceleration*HEIGHT
                    rear_load=9.81*LF+acceleration*HEIGHT
                    r_dot=MU*MASS/(INERTIA*WHEELBASE)*(LF*CSF*front_load*delta+(LR*CSR*rear_load-LF*CSF*front_load)*beta-(LF*LF*CSF*front_load+LR*LR*CSR*rear_load)*rate/safe_v)
                    b_dot=MU/(safe_v*WHEELBASE)*(CSF*front_load*delta-(CSR*rear_load+CSF*front_load)*beta+(CSR*rear_load*LR-CSF*front_load*LF)*rate/safe_v)-rate
                    provisional_beta=beta+b_dot*dt;provisional_rate=rate+r_dot*dt
                    r_dot2=MU*MASS/(INERTIA*WHEELBASE)*(LF*CSF*front_load*delta+(LR*CSR*rear_load-LF*CSF*front_load)*provisional_beta-(LF*LF*CSF*front_load+LR*LR*CSR*rear_load)*provisional_rate/safe_v)
                    b_dot2=MU/(safe_v*WHEELBASE)*(CSF*front_load*delta-(CSR*rear_load+CSF*front_load)*provisional_beta+(CSR*rear_load*LR-CSF*front_load*LF)*provisional_rate/safe_v)-provisional_rate
                    low=v<2.5
                    k_beta=np.arctan(np.tan(delta)*LR/WHEELBASE)
                    k_rate=v*np.cos(k_beta)*np.tan(delta)/WHEELBASE
                    next_beta=np.where(low,k_beta,beta+.5*(b_dot+b_dot2)*dt)
                    next_rate=np.where(low,k_rate,rate+.5*(r_dot+r_dot2)*dt)
                    mid_yaw=yaw+.5*(rate+next_rate)*dt/2
                    mid_beta=.5*(beta+next_beta)
                    mid_speed=np.maximum(0.,v+.5*acceleration*dt)
                    x+=mid_speed*np.cos(mid_yaw+mid_beta)*dt
                    y+=mid_speed*np.sin(mid_yaw+mid_beta)*dt
                    yaw+=.5*(rate+next_rate)*dt
                    v=np.maximum(0.,v+acceleration*dt)
                    beta=np.clip(next_beta,-.5,.5);rate=np.clip(next_rate,-5.,5.)
                    invalid|=(np.abs(next_beta)>.28)|(np.abs(next_rate)>4.)
                rear_x=x-LR*np.cos(yaw);rear_y=y-LR*np.sin(yaw)
                rear_beta=np.arctan2(v*np.sin(beta)-LR*rate,np.maximum(v*np.cos(beta),.1))
                trajectory[:,j,:]=np.column_stack([rear_x,rear_y,yaw,yaw+rear_beta])
                cost+=1.2*(v-speeds[j])**2+35*np.maximum(np.abs(v*rate)-self.lateral,0.)**2
                cost+=80*np.maximum(np.abs(beta)-.13,0.)**2
            centers=np.stack([np.stack([trajectory[:,:,0]+o*np.cos(trajectory[:,:,2]),trajectory[:,:,1]+o*np.sin(trajectory[:,:,2])],axis=-1) for o in (.02,.26)],axis=-2)
            distance,_=tree.query(centers.reshape(-1,2))
            margin=distance.reshape(self.samples,self.steps,2).min(axis=-1)-.24
            path_error,near=ref_tree.query(trajectory[:,:,:2].reshape(-1,2))
            near=np.clip(near.reshape(self.samples,self.steps)-1,0,self.steps-1)
            heading_error=(trajectory[:,:,3]-heading[near]+np.pi)%(2*np.pi)-np.pi
            cost+=45*np.sum(path_error.reshape(self.samples,self.steps)**2,axis=1)+2*np.sum(heading_error**2,axis=1)
            cost+=3500*np.sum(np.maximum(.11-margin,0.)**2,axis=1)
            feasible=np.all(margin>=required_margin[None,:],axis=1)&(~invalid)
            cost+=1e6*(~feasible)
            cost-=8*np.linalg.norm(trajectory[:,-1,:2],axis=1)
            order=np.argsort(cost);winner=int(order[0])
            if cost[winner]<best_cost:
                best_cost=float(cost[winner]);best=controls[winner].copy();best_margin=float(margin[winner].min())
                self.last_feasible=bool(feasible[winner])
                if invalid[winner]:best_margin=-1.
            elite=controls[order[:6]]
            mean=elite.mean(axis=0);sigma=np.maximum(elite.std(axis=0),[.005,.15])
        self.warm=best.copy()
        return float(best[0,0]),float(best[0,1]),best_margin,best_cost


class RacingMPC:
    def __init__(self,max_speed=DEFAULT_MAX_SPEED,horizon=1.2,lateral=5.,braking=4.):
        self.limit=validate_max_speed(max_speed);self.braking=float(braking)
        self.solver=DynamicShootingMPC(horizon,lateral=lateral,braking=braking)
        self.command_steer=0.;self.estimated_steer=0.;self.steering_rate=6.4
        self.debug={};self.compute_ms=0.

    def step(self,scan,motion,reference,speed_reference,dt=.04,error=0.,profile_cap=None):
        start=time.perf_counter();dt=float(np.clip(dt,.005,.1))
        self.debug={}
        ranges=np.asarray(scan.ranges,dtype=float)
        if not np.isfinite([scan.angle_min,scan.angle_increment,scan.range_max,*motion]).all() or scan.range_max<1. or scan.angle_increment==0:
            return self.command_steer,0.,'race_invalid_scan_or_motion'
        angles=scan.angle_min+np.arange(len(ranges))*scan.angle_increment
        front=np.abs(angles)<1.55
        valid=(np.isfinite(ranges)&(ranges>.03))|np.isposinf(ranges)
        if len(ranges)<30 or front.sum()<20 or valid[front].mean()<.8:
            return self.command_steer,0.,'race_invalid_scan'
        r=np.clip(np.nan_to_num(ranges,nan=.05,posinf=scan.range_max,neginf=.05),.05,scan.range_max)
        hit=r<.995*scan.range_max
        points=np.column_stack([r[hit]*np.cos(angles[hit])+LIDAR_OFFSET,r[hit]*np.sin(angles[hit])])
        if not len(points):points=np.array([[100.,100.]])
        tree=cKDTree(points)
        self.estimated_steer+=np.clip((1-np.exp(-8*dt))*(self.command_steer-self.estimated_steer),-3.2*dt,3.2*dt)
        speed=math.hypot(motion[0],motion[1]+LR*motion[2])
        distance=np.arange(.2,min(24.,scan.range_max-1.)+.01,.2)
        route=reference(distance)
        tangent=np.gradient(route,axis=0);tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
        centers=np.stack([route+o*tangent for o in (.02,.26)],axis=1)
        d,_=tree.query(centers.reshape(-1,2))
        blocked=d.reshape(-1,2).min(axis=1)<.34
        free=float(distance[np.argmax(blocked)]-.2) if blocked.any() else float(distance[-1])
        b=self.braking;reaction=.25
        stopping=max(0.,-b*reaction+math.sqrt((b*reaction)**2+2*b*max(0.,free-.65)))
        cap=min(self.limit,stopping)
        # The global backward braking pass is authoritative, not merely a soft
        # future cost. A finite sampling optimizer must not discover braking late.
        route_speeds=speed_reference(distance)
        preview_profile_cap=float(np.sqrt(route_speeds**2+2*b*distance).min())
        cap=min(cap,float(np.sqrt(route_speeds**2+2*b*distance).min()))
        if profile_cap is not None:cap=min(cap,float(profile_cap))
        if error>.35:cap=min(cap,3.)
        self.debug={'route_free':free,'limit_cap':self.limit,'lidar_braking_cap':stopping,
                    'preview_profile_cap':preview_profile_cap,
                    'guide_profile_cap':float(profile_cap) if profile_cap is not None else float('nan'),
                    'tracking_error_cap':3. if error>.35 else self.limit,
                    'tracking_error':float(error),'route_cloud_distance_min':float(d.min()),
                    'solver_input_cap':cap,'vehicle_cap':VEHICLE_MAX_SPEED,
                    'model_lateral_budget':self.solver.lateral,'model_braking_budget':self.braking,
                    'model_acceleration_max':9.51,
                    'model_power_acceleration_max':min(9.51,9.51*7.319/max(speed,.1))}
        if free<.8:
            self.debug.update(cap=0.,reason='race_lidar_stop');return self.command_steer,0.,'race_lidar_stop'
        # Reference distances use measured motion and a bounded acceleration preview.
        times=np.arange(1,self.solver.steps+1)*self.solver.dt
        stations=np.minimum(speed*times+2.*times**2,np.maximum(.7,cap)*times)
        stations=np.maximum(stations,np.arange(1,len(times)+1)*.05)
        ref=reference(stations)
        speeds=np.minimum(cap,speed_reference(stations))
        steer,command,margin,cost=self.solver.solve(motion,self.estimated_steer,ref,tree=tree,speeds=speeds)
        raw_command=float(command)
        self.debug.update(mpc_target_min=float(speeds.min()),mpc_target_max=float(speeds.max()),
                          mpc_raw_command=raw_command,solver_feasible=bool(self.solver.last_feasible))
        steer=float(np.clip(steer,self.command_steer-self.steering_rate*dt,self.command_steer+self.steering_rate*dt))
        if not self.solver.last_feasible:
            command=0.;reason='race_mpc_braking_infeasible'
            look=reference(np.array([max(1.,.3*speed)]))[0]
            recovery=float(steering_feedforward(2*look[1]/max(float(look@look),.5),speed))
            steer=float(np.clip(recovery,self.command_steer-self.steering_rate*dt,self.command_steer+self.steering_rate*dt))
        else:
            command=min(command,cap);reason='dynamic_race_mpc'
        self.command_steer=steer
        self.debug.update(cap=cap,mpc_margin=margin,mpc_cost=cost,speed=speed,reason=reason)
        self.compute_ms=1000*(time.perf_counter()-start)
        return steer,float(command),reason
