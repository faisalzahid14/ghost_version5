"""Bounded sector learning on an anchor route generated from current-run sensors."""
import math,os,zipfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

class SectorLearner:
    def __init__(self,points,initial_pace=.97,adaptation_enabled=True):
        self.adaptation_enabled=bool(adaptation_enabled)
        p=np.asarray(points,float)
        edge=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1);length=float(edge.sum())
        count=int(np.clip(math.ceil(length/5.),8,256))
        arc=np.r_[0.,np.cumsum(edge)]
        stations=np.arange(count)*length/count;closed=np.vstack([p,p[0]])
        self.anchors=np.column_stack([np.interp(stations,arc,closed[:,i]) for i in range(2)])
        self.tree=cKDTree(self.anchors);self.count=count
        self.pace=np.full(count,initial_pace);self.validated=np.full(count,.85)
        self.seen=np.zeros(count,dtype=np.int64);self.revision=0
        self.samples=np.zeros(count,dtype=int);self.sum_speed=np.zeros(count);self.sum_command=np.zeros(count)
        self.max_error=np.zeros(count);self.max_lateral=np.zeros(count);self.max_slip=np.zeros(count)
        self.min_clearance=np.full(count,np.inf);self.saturation=np.zeros(count,dtype=int)
        self.interventions=np.zeros(count,dtype=int);self.used_pace=self.pace.copy()
        self.lap_collision=False;self.previous_index=None
    def index(self,pose):
        distance,index=self.tree.query(pose[:2])
        return int(index) if distance<3. else None
    def observe(self,pose,speed,command,error,steer,lateral,slip,clearance,intervention):
        i=self.index(pose)
        if i is None or not np.isfinite([speed,command,error,steer,lateral,slip,clearance]).all():return None
        self.samples[i]+=1;self.sum_speed[i]+=speed;self.sum_command[i]+=command
        self.max_error[i]=max(self.max_error[i],abs(error));self.max_lateral[i]=max(self.max_lateral[i],abs(lateral))
        self.max_slip[i]=max(self.max_slip[i],abs(slip));self.min_clearance[i]=min(self.min_clearance[i],clearance)
        self.saturation[i]+=abs(steer)>.95*.4189;self.interventions[i]+=bool(intervention)
        # Unsafe sectors slow locally. Existing safety guards remain authoritative.
        if self.adaptation_enabled and (error>.28 or clearance<.05 or abs(slip)>.16 or intervention):
            new=max(.70,self.pace[i]-.02)
            if new<self.pace[i]-1e-9:
                self.pace[i]=new;self.validated[i]=min(self.validated[i],new);self.revision+=1
        self.previous_index=i
        return i
    def finish_lap(self):
        valid=(self.samples>=4)&(self.max_error<.24)&(self.min_clearance>.06)&(self.max_slip<.13)&(self.interventions==0)&(not self.lap_collision)
        stable=valid&(self.max_error<.15)&(self.min_clearance>.15)&(self.max_slip<.08)&(self.saturation==0)
        achieved=self.sum_speed/np.maximum(self.sum_command,1e-6)
        valid&=achieved>.75;stable&=achieved>.85
        self.validated[valid]=np.maximum(self.validated[valid],self.used_pace[valid])
        self.seen[valid]+=1
        if self.adaptation_enabled:self.pace[stable]=np.minimum(1.,self.pace[stable]+.01)
        coverage=float(np.mean(self.samples>=4))
        report=dict(coverage=coverage,valid_sectors=int(valid.sum()),stable_sectors=int(stable.sum()),
                    min_clearance=float(self.min_clearance.min()),max_error=float(self.max_error.max()),
                    collision=bool(self.lap_collision))
        self.revision+=1;self.used_pace=self.pace.copy()
        self.samples[:]=0;self.sum_speed[:]=0.;self.sum_command[:]=0.
        self.max_error[:]=0.;self.max_lateral[:]=0.;self.max_slip[:]=0.
        self.min_clearance[:]=np.inf;self.saturation[:]=0;self.interventions[:]=0
        self.lap_collision=False
        return report
    def caps(self,points,nominal,validated=False):
        if not self.adaptation_enabled:return np.asarray(nominal).copy()
        _,indices=self.tree.query(points)
        pace=self.validated if validated else self.pace
        # Neighbor minima prevent optimistic jumps between adjacent spatial sectors.
        conservative=np.minimum(pace,np.minimum(np.roll(pace,1),np.roll(pace,-1)))
        return np.asarray(nominal)*conservative[indices]
    def save(self,directory):
        if directory is None:return
        path=Path(directory)/'sector_learning.npz';tmp=path.with_suffix('.npz.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,schema=3,anchors=self.anchors,pace=self.pace,
                validated=self.validated,seen=self.seen)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    def load(self,directory):
        if directory is None:return False
        try:
            p=Path(directory)/'sector_learning.npz'
            if p.stat().st_size>100000:return False
            with np.load(p,allow_pickle=False) as d:
                anchor=np.asarray(d['anchors']);pace=np.asarray(d['validated'])
                if int(d['schema'])!=3 or anchor.shape!=self.anchors.shape or pace.shape!=(self.count,):return False
                if not np.isfinite(anchor).all() or not np.isfinite(pace).all() or np.any(pace<.7) or np.any(pace>1):return False
                if np.max(np.linalg.norm(anchor-self.anchors,axis=1))>2.:return False
                seen=np.asarray(d['seen'])
                if seen.shape!=(self.count,) or not np.isfinite(seen).all() or np.any(seen<0) or np.any(seen>1000000):return False
                self.pace=pace.copy();self.validated=pace.copy();self.seen=seen.astype(np.int64)
            self.used_pace=self.pace.copy()
            return True
        except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):return False
