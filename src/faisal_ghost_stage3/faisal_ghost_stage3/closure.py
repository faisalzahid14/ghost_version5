"""Prepare a provisional loop only when its short final link is already observed."""
import math
import numpy as np
from scipy.spatial import cKDTree
from .practice_optimizer import contains

def connector(pose,start_pose,free,occupied,maximum=18.):
    start=np.asarray(start_pose[:2]);here=np.asarray(pose[:2]);difference=start-here
    length=float(np.linalg.norm(difference))
    if not 4.<length<maximum or len(free)<200 or len(occupied)<50:return None
    direction=difference/length
    if direction@np.array([math.cos(pose[2]),math.sin(pose[2])])<.985:return None
    if math.cos(pose[2]-start_pose[2])<.985:return None
    points=here+np.linspace(0.,1.,max(3,int(math.ceil(length/.15))+1))[:,None]*difference
    centres=points[:,None,:]+np.array([.02,.26])[None,:,None]*direction
    distance,_=cKDTree(occupied).query(centres.reshape(-1,2))
    if distance.min()<.34:return None
    angle=np.arange(12)*2*np.pi/12
    stencil=np.vstack([[0.,0.],.28*np.column_stack([np.cos(angle),np.sin(angle)])])
    if not contains(free,centres[:,:,None,:]+stencil[None,None,:,:]).all():return None
    return points

def matches_driven_loop(points,closing_link,start_index):
    p=np.asarray(points);tail=p[max(0,start_index-2):]
    if len(tail)<5:return False
    distance,_=cKDTree(np.vstack([tail,p[0]])).query(closing_link)
    return bool(np.max(distance)<.65)
