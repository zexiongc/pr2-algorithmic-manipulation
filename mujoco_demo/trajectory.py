"""Timed smooth joint trajectories with checked spline interpolation."""
import numpy as np
from scipy.interpolate import CubicSpline
from .planning import PlanningError

class Trajectory:
    def __init__(self, path, duration, planner):
        self.path = np.array(path)
        lengths=np.linalg.norm(np.diff(self.path,axis=0),axis=1)
        keep=np.r_[True,lengths>1e-7];self.path=self.path[keep]
        if len(self.path)<2:self.path=np.vstack([self.path,self.path])
        lengths=np.maximum(np.linalg.norm(np.diff(self.path,axis=0),axis=1),1e-5)
        knots=np.r_[0,np.cumsum(lengths)];knots/=knots[-1]
        self.spline=CubicSpline(knots,self.path,bc_type='clamped')
        grid=np.linspace(0,1,max(150,len(path)*12))
        self.smooth=all(planner.valid(q) for q in self.spline(grid))
        if self.smooth:
            vmax=np.max(abs(self.spline(grid,1)))
            amax=np.max(abs(self.spline(grid,2)))
            self.duration=max(duration,vmax/.45,np.sqrt(amax/.65))
        else:
            # Each checked edge gets a quintic stop at its endpoint. Never use
            # an unchecked spline or an unchecked interpolation fallback.
            if not all(planner.edge(a,b) for a,b in zip(self.path[:-1],self.path[1:])):
                raise PlanningError('Trajectory interpolation collision')
            delta=np.max(abs(np.diff(self.path,axis=0)),axis=1)
            # Quintic s(u) has max |s'|=1.875 and max |s''|=10/sqrt(3).
            # Small RRT edges also need an acceleration-based minimum duration.
            self.times=np.maximum.reduce([duration*lengths/lengths.sum(),
                1.875*delta/.4,np.sqrt((10/np.sqrt(3))*delta/.65)])
            self.ends=np.r_[0,np.cumsum(self.times)]
            self.duration=self.ends[-1]

    def sample(self,t):
        if self.smooth:
            u=np.clip(t/self.duration,0,1)
            return self.spline(u),self.spline(u,1)/self.duration
        i=min(len(self.times)-1,max(0,np.searchsorted(self.ends,t,side='right')-1))
        u=np.clip((t-self.ends[i])/self.times[i],0,1)
        s=10*u**3-15*u**4+6*u**5
        ds=(30*u**2-60*u**3+30*u**4)/self.times[i]
        delta=self.path[i+1]-self.path[i]
        return self.path[i]+s*delta,ds*delta
