"""Nominal F1TENTH model prediction; no simulator imports or track data.

Numba compilation is cache-free. Integration includes speed and steering servos,
load transfer, actual low-speed model switch and command delay. This model is
optional until native integration tests qualify it.
"""
import math
import numpy as np
from numba import njit

@njit(cache=False,nogil=True)
def derivative(z,steer,speed):
    x,y,d,v,yaw,r,beta=z
    delta_dot=max(-3.2,min(3.2,8.*(steer-d)))
    if (d<=-.4189 and delta_dot<0.) or (d>=.4189 and delta_dot>0.):delta_dot=0.
    gain=(4.755 if speed>v else 19.02) if v>0. else .951
    acc=max(-9.51,min(9.51*min(1.,7.319/max(v,.1)),gain*(speed-v)))
    if (v>=20. and acc>0.) or (v<=0. and acc<0.):acc=0.
    L=.3302;lr=.17145;lf=.15875
    out=np.empty(7);out[2]=delta_dot;out[3]=acc
    if v<.5:
        bh=math.atan(math.tan(d)*lr/L)
        bd=(lr/(L*math.cos(d)**2))/(1.+(math.tan(d)*lr/L)**2)*delta_dot
        out[0]=v*math.cos(yaw+bh);out[1]=v*math.sin(yaw+bh)
        out[4]=v*math.cos(bh)*math.tan(d)/L
        out[5]=(acc*math.cos(beta)*math.tan(d)-v*math.sin(beta)*math.tan(d)*bd+v*math.cos(beta)*delta_dot/(math.cos(d)**2))/L
        out[6]=bd
    else:
        gf=9.81*lr-acc*.074;gr=9.81*lf+acc*.074
        out[0]=v*math.cos(yaw+beta);out[1]=v*math.sin(yaw+beta);out[4]=r
        out[5]=1.0489*3.74/(.04712*L)*(lf*4.718*gf*d+(lr*5.4562*gr-lf*4.718*gf)*beta-(lf*lf*4.718*gf+lr*lr*5.4562*gr)*r/v)
        out[6]=1.0489/(v*L)*(4.718*gf*d-(5.4562*gr+4.718*gf)*beta+(5.4562*gr*lr-4.718*gf*lf)*r/v)-r
    return out


@njit(cache=False,nogil=True)
def forecast(path,arc,heading,curvature,profile,gains,z,previous,previous_speed,cap,preview,offset,first_delta,first_speed,preview_gains,preview_affine,command_rate=1.5):
    result=np.empty((15,3));L=.3302;lr=.17145
    under=3.74/L*(lr/(1.0489*3.74*9.81*lr/L*4.718)-.15875/(1.0489*3.74*9.81*.15875/L*5.4562))
    for step in range(15):
        v=max(.5,z[3]);rearx=z[0]-lr*math.cos(z[4]);reary=z[1]-lr*math.sin(z[4])
        nearest=0;best=1e9
        for i in range(len(path)):
            dist=(rearx-path[i,0])**2+(reary-path[i,1])**2
            if dist<best:best=dist;nearest=i
        sample=nearest;best=1e9
        for i in range(nearest,len(path)):
            dist=abs(arc[i]-(arc[nearest]+preview*v))
            if dist<best:best=dist;sample=i
        k=curvature[sample];bff=(lr-v*v/(1.0489*9.81*5.4562))*k;dff=k*(L+under*v*v)
        ey=(reary-path[nearest,1])*math.cos(heading[nearest])-(rearx-path[nearest,0])*math.sin(heading[nearest])
        ep=(z[4]-heading[nearest]+bff-lr*k+math.pi)%(2*math.pi)-math.pi
        state=np.array([ey,ep,z[6]-bff,z[5]-v*k,z[2]-dff])
        gi=max(0,min(len(gains)-1,int(round(v*2))-1));desired=dff
        for j in range(5):desired-=gains[gi,j]*state[j]
        if len(preview_gains)>0:
            row=min(len(preview_gains)-1,int(step*.04/.05))
            raw=np.array([ey,(z[4]-heading[nearest]+math.pi)%(2*math.pi)-math.pi,z[6],z[5],z[2],previous])
            desired=-preview_affine[row]
            for j in range(6):desired-=preview_gains[row,j]*raw[j]
        desired=max(-.4189,min(.4189,desired));desired=max(previous-command_rate*.04,min(previous+command_rate*.04,desired))
        speed=min(cap,profile[nearest],v+offset)
        if step==0:desired=first_delta;speed=first_speed
        for sub in range(8):
            u=previous if sub<2 else desired;vr=previous_speed if sub<2 else speed
            a=derivative(z,u,vr);b=derivative(z+.0025*a,u,vr);c=derivative(z+.0025*b,u,vr);d=derivative(z+.005*c,u,vr)
            z+=.005/6.*(a+2*b+2*c+d)
            z[2]=max(-.4189,min(.4189,z[2]));z[3]=max(0.,min(20.,z[3]))
        previous=desired;previous_speed=speed
        result[step,0]=z[0]-lr*math.cos(z[4]);result[step,1]=z[1]-lr*math.sin(z[4]);result[step,2]=z[4]
    return result
