"""Practice-only corridor observation and bounded trajectory optimization.

Inputs are live scans and odometry. No map topic, track file, pretrained route,
or simulator internals are used. Background work never publishes commands.
"""
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from numba import njit
from scipy.optimize import lsq_linear
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .core import LearnedLap, LIDAR_OFFSET


CELL = .15


def encode_cells(xy):
    indices = np.floor(np.asarray(xy)/CELL).astype(np.int64)
    return (indices[...,0].astype(np.uint32).astype(np.uint64)<<np.uint64(32)) | indices[...,1].astype(np.uint32).astype(np.uint64)


def decode_cells(keys):
    k = np.asarray(keys,dtype=np.uint64)
    return (np.column_stack([(k>>np.uint64(32)).astype(np.uint32).view(np.int32),
                             k.astype(np.uint32).view(np.int32)]).astype(float)+.5)*CELL


def contains(keys, points):
    query=encode_cells(points)
    if not len(keys):
        return np.zeros(query.shape,dtype=bool)
    indices=np.searchsorted(keys,query)
    return keys[np.minimum(indices,len(keys)-1)]==query


class ObservedCorridor:
    def __init__(self):
        self.free=np.empty(0,dtype=np.uint64)
        self.occupied=np.empty(0,dtype=np.uint64)
        self.scans=0

    def observe(self,pose,ranges,angle_min,increment,range_max):
        raw=np.asarray(ranges,dtype=float)[::4]
        if len(raw)<10 or not np.isfinite([*pose,angle_min,increment,range_max]).all() or range_max<.5 or increment==0:
            return
        valid=(np.isfinite(raw)&(raw>.05))|np.isposinf(raw)
        a=angle_min+np.arange(len(raw))*increment*4
        a=a[valid]+pose[2]
        r=np.minimum(np.nan_to_num(raw[valid],posinf=range_max),15.)
        if not len(r):
            return
        origin=np.array(pose[:2])+LIDAR_OFFSET*np.array([np.cos(pose[2]),np.sin(pose[2])])
        distances=np.arange(.075,15.,.075)
        visible=distances[None,:] < np.maximum(0.,r[:,None]-.15)
        xy=origin+distances[None,:,None]*np.stack([np.cos(a),np.sin(a)],axis=-1)[:,None,:]
        self.free=np.union1d(self.free,encode_cells(xy[visible]))
        hit=np.isfinite(raw[valid])&(raw[valid]<min(15.,.995*range_max))
        endpoints=origin+r[hit,None]*np.stack([np.cos(a[hit]),np.sin(a[hit])],axis=-1)
        self.occupied=np.union1d(self.occupied,encode_cells(endpoints))
        # A bounded budget rather than saving every scan.
        if len(self.free)>400000 or len(self.occupied)>100000:
            raise ValueError('Practice corridor budget exceeded')
        self.scans+=1


def curvature_cost(points):
    p=np.asarray(points)
    a=p-np.roll(p,1,axis=0);b=np.roll(p,-1,axis=0)-p
    curvature=2*(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1),1e-8)
    ds=.5*(np.linalg.norm(a,axis=1)+np.linalg.norm(b,axis=1))
    return float(np.sum(curvature**2*ds))


def dense_path(points, spacing=.08):
    p=np.asarray(points)
    length=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
    cumulative=np.r_[0.,np.cumsum(length)]
    stations=np.arange(0,cumulative[-1],spacing)
    closed=np.vstack([p,p[0]])
    return CubicSpline(cumulative,closed,bc_type='periodic')(stations)


def speed_profile(points,max_speed=6.,lateral=2.6,accel=2.5,brake=2.5):
    p=np.asarray(points)
    a=p-np.roll(p,2,axis=0);b=np.roll(p,-2,axis=0)-p
    k=2*(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1),1e-8)
    velocity=np.minimum(max_speed,np.sqrt(lateral/np.maximum(np.abs(k),.005)))
    ds=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
    return cyclic_envelope(velocity,ds,accel,brake)

@njit(cache=False,nogil=True)
def cyclic_envelope(velocity,ds,accel,brake):
    n=len(velocity)
    for _ in range(4):
        for i in range(n-1,-1,-1):
            j=(i+1)%n
            velocity[i]=min(velocity[i],np.sqrt(velocity[j]**2+2*brake*ds[i]))
        for i in range(n):
            j=(i+1)%n
            velocity[j]=min(velocity[j],np.sqrt(velocity[i]**2+2*accel*ds[i]))
    return velocity


def _optimize_corridor_pass(recorded,free,occupied,max_speed=6.,lateral=2.6,accel=2.5,brake=2.5):
    start=time.perf_counter()
    reference=LearnedLap(recorded).points[::2]
    n=len(reference)
    if len(occupied)<50 or len(free)<200:
        raise ValueError('Not enough observed corridor data')
    tree=cKDTree(decode_cells(occupied))
    tangents=np.roll(reference,-2,axis=0)-np.roll(reference,2,axis=0)
    tangents/=np.maximum(np.linalg.norm(tangents,axis=1)[:,None],1e-6)
    normals=np.column_stack([-tangents[:,1],tangents[:,0]])
    offsets=np.arange(-.9,.901,.05)
    candidates=reference[:,None,:]+normals[:,None,:]*offsets[None,:,None]
    distance,_=tree.query(candidates.reshape(-1,2))
    safe=(distance.reshape(n,-1)>.41)&contains(free,candidates)
    zero=int(np.argmin(np.abs(offsets)))
    low=np.zeros(n);high=np.zeros(n)
    for i in range(n):
        # An exploratory lap may hug a wall. Permit moving away into the
        # connected observed corridor instead of pinning that point to zero.
        connected=(distance.reshape(n,-1)[i]>.20)&contains(free,candidates[i])
        lo=hi=zero
        if connected[zero]:
            while lo>0 and connected[lo-1]:lo-=1
            while hi+1<len(offsets) and connected[hi+1]:hi+=1
        valid=np.flatnonzero(safe[i] & (np.arange(len(offsets))>=lo)&(np.arange(len(offsets))<=hi))
        left=right=int(valid[np.argmin(np.abs(offsets[valid]))]) if len(valid) else zero
        if safe[i,left]:
            while left>0 and safe[i,left-1]:left-=1
            while right+1<len(offsets) and safe[i,right+1]:right+=1
        low[i]=offsets[left];high[i]=offsets[right]
    low-=1e-8;high+=1e-8
    # Quadratic surrogate: minimize second differences of a closed, uniformly
    # sampled path, with bounded lateral shifts and small regularization.
    rows=[];cols=[];values=[]
    for axis in range(2):
        for i in range(n):
            for j,mult in (((i-1)%n,1.),(i,-2.),((i+1)%n,1.)):
                rows.append(axis*n+i);cols.append(j);values.append(mult*normals[j,axis])
    matrix=sparse.coo_matrix((values,(rows,cols)),shape=(2*n,n)).tocsr()
    second=np.roll(reference,1,axis=0)-2*reference+np.roll(reference,-1,axis=0)
    matrix=sparse.vstack([matrix,.015*sparse.eye(n)],format='csr')
    target=np.r_[-second[:,0],-second[:,1],np.zeros(n)]
    solution=lsq_linear(matrix,target,bounds=(low,high),lsmr_tol=1e-5,max_iter=35)
    if not np.isfinite(solution.x).all():
        raise ValueError('Optimizer returned nonfinite offsets')
    old_cost=curvature_cost(reference)
    # Validate the full chassis swept through densely interpolated geometry.
    for scale in (1.,.75,.5,.25):
        points=dense_path(reference+normals*(scale*solution.x[:,None]))
        tangent=np.roll(points,-1,axis=0)-np.roll(points,1,axis=0)
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-8)
        centers=np.stack([points+o*tangent for o in (.02,.26)],axis=1)
        distance,_=tree.query(centers.reshape(-1,2))
        angles=np.arange(12)*2*np.pi/12
        offsets=np.vstack([[0.,0.],.28*np.column_stack([np.cos(angles),np.sin(angles)])])
        footprint=centers[:,:,None,:]+offsets[None,None,:,:]
        if distance.min()<.34 or not contains(free,footprint).all():
            continue
        cost=curvature_cost(points)
        if cost >= old_cost*.995:
            continue
        velocity=speed_profile(points,max_speed,lateral,accel,brake)
        ds=np.linalg.norm(np.roll(points,-1,axis=0)-points,axis=1)
        return dict(points=points,speed=velocity,curvature_before=old_cost,
                    curvature_after=cost,predicted_lap_seconds=float(np.sum(2*ds/np.maximum(velocity+np.roll(velocity,-1),.1))),
                    min_observed_body_margin=float(distance.min()-.24),
                    solve_seconds=time.perf_counter()-start,shift_scale=scale)
    raise ValueError('No improved line passed the observed-corridor footprint checks')


def optimize_corridor(recorded,free,occupied,max_speed=6.,lateral=2.6,accel=2.5,brake=2.5):
    """Successive corridor-constrained refinements; each candidate is revalidated."""
    start=time.perf_counter()
    best=_optimize_corridor_pass(recorded,free,occupied,max_speed,lateral,accel,brake)
    original_cost=best['curvature_before']
    accepted=1
    for _ in range(2):
        try:
            candidate=_optimize_corridor_pass(best['points'],free,occupied,max_speed,lateral,accel,brake)
        except ValueError:
            break
        if candidate['curvature_after']>=best['curvature_after']*.995:
            break
        if candidate['predicted_lap_seconds']>best['predicted_lap_seconds']*1.001:
            break
        best=candidate
        accepted+=1
    best['curvature_before']=original_cost
    best['refinement_passes']=accepted
    best['solve_seconds']=time.perf_counter()-start
    return best


class OptimizedLap(LearnedLap):
    optimized=True

    def __init__(self,points,velocity):
        velocity=np.asarray(velocity,dtype=float)
        if velocity.shape!=(len(points),) or not np.isfinite(velocity).all() or np.any(velocity<=0) or np.any(velocity>30):
            raise ValueError('Invalid learned speed profile')
        p=np.asarray(points)
        lengths=np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1)
        super().__init__(p)
        self.velocity=np.interp(np.arange(len(self.points))*self.ds,np.r_[0.,np.cumsum(lengths)],np.r_[velocity,velocity[0]])

    def guide(self,pose,speed):
        steer,cap,error=super().guide(pose,speed)
        braking=float(getattr(self,'braking',2.5))
        count=max(10,int((speed*speed/(2*braking)+4)/self.ds))
        idx=(self.index+np.arange(count))%len(self.points)
        braking_caps=np.sqrt(self.velocity[idx]**2+2*braking*np.arange(count)*self.ds)
        profile_cap=float(braking_caps.min())
        return steer,profile_cap if getattr(self,'race_profile',False) else min(cap,profile_cap),error


def load_optimized(directory):
    if directory is None:return None
    try:
        path=Path(directory)/'optimized_lap.npz'
        if path.stat().st_size>2_000_000:return None
        with np.load(path,allow_pickle=False) as data:
            if int(data['schema'])!=1:return None
            return OptimizedLap(data['points'],data['speed'])
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
        return None


class PracticeOptimizer:
    def __init__(self,enabled,directory,max_speed=6.,lateral=2.6,accel=2.5,brake=2.5):
        self.enabled=bool(enabled and directory is not None)
        self.directory=Path(directory) if directory is not None else None
        self.max_speed=max_speed
        self.lateral,self.accel,self.brake=lateral,accel,brake
        self.map=ObservedCorridor()
        self.executor=ThreadPoolExecutor(max_workers=1) if self.enabled else None
        self.mapping=None
        self.optimization=None
        self.last_scan=-1.
        self.status='collecting corridor' if self.enabled else 'inactive'
        self.saved=False;self.generation=0

    def observe(self,pose,scan,now):
        if not self.enabled or now-self.last_scan<.2:return
        if self.mapping is not None and not self.mapping.done():return
        if self.mapping is not None:
            try:self.mapping.result()
            except (ValueError,MemoryError):self.status='corridor collection budget/validation failure';self.enabled=False;return
        self.last_scan=now
        self.mapping=self.executor.submit(self.map.observe,tuple(pose),np.asarray(scan.ranges).copy(),scan.angle_min,scan.angle_increment,scan.range_max)

    def schedule(self,recorded):
        if not self.enabled or self.saved or (self.optimization is not None and not self.optimization.done()):return
        self.generation+=1
        self.optimization=self.executor.submit(self._optimize,np.asarray(recorded).copy(),self.generation)

    def invalidate(self):
        self.generation+=1;self.saved=False
        if self.optimization is not None:self.optimization.cancel()
        self.optimization=None

    def _optimize(self,recorded,generation=None):
        try:
            if generation is not None and generation!=self.generation:return
            temporary=self.directory/'observed_corridor.npz.tmp'
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,free=self.map.free,occupied=self.map.occupied,cell=np.array(CELL))
                stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,self.directory/'observed_corridor.npz')
            result=optimize_corridor(recorded,self.map.free,self.map.occupied,self.max_speed,self.lateral,self.accel,self.brake)
            if generation is not None and generation!=self.generation:return
            # Persist only runtime observations and their derived route, in the
            # practice directory provided by the platform.
            for name,arrays in [('optimized_lap.npz',dict(schema=np.array(1),**result))]:
                tmp=self.directory/(name+'.tmp')
                with tmp.open('wb') as stream:
                    np.savez_compressed(stream,**arrays);stream.flush();os.fsync(stream.fileno())
                if generation is not None and generation!=self.generation:
                    tmp.unlink(missing_ok=True);return
                os.replace(tmp,self.directory/name)
            self.saved=True
            self.status=f"optimized route saved: curvature {result['curvature_before']:.2f}->{result['curvature_after']:.2f}; estimated lap {result['predicted_lap_seconds']:.2f}s; solve {result['solve_seconds']:.2f}s"
        except (OSError,ValueError,MemoryError,RuntimeError,np.linalg.LinAlgError) as exc:
            self.status='optimization deferred: '+str(exc)

    def close(self):
        if self.executor is not None:self.executor.shutdown(wait=False,cancel_futures=True)
