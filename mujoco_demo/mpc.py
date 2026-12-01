"""Condensed joint-space acceleration MPC with inverse-dynamics torque bounds.

A receding-horizon OSQP problem predicts q/v over 0.2 s. Inertia and bias are
frozen for each QP and refreshed at the next solve. The optimized acceleration
is realized through inverse dynamics; this is not nonlinear contact MPC.
"""
import time
import numpy as np
import osqp
from scipy import sparse
from scipy.linalg import solve_discrete_are


class MPCError(RuntimeError):
    pass


class JointMPC:
    def __init__(self, lower, upper, torque_limit=150., *, dt=.01, horizon=20):
        self.n=len(lower);self.dt=dt;self.N=horizon;self.size=self.n*self.N
        self.lower=np.asarray(lower);self.upper=np.asarray(upper)
        self.torque_limit=float(torque_limit)
        self.velocity_limit=1.;self.acceleration_limit=8.
        h=dt;n=self.n;N=horizon
        k=np.arange(N)[:,None];i=np.arange(N)[None,:]
        self.Sq=np.kron(np.where(i<=k,(k-i+.5)*h*h,0.),np.eye(n))
        self.Sv=np.kron(np.where(i<=k,h,0.),np.eye(n))
        self.times=h*np.arange(1,N+1)
        self.Wq=np.full(self.size,1e4);self.Wv=np.full(self.size,20.)
        self.D=np.eye(self.size)-np.eye(self.size,k=-n)
        self.slew_weight=.005
        terminal=solve_discrete_are(np.array([[1.,h],[0.,1.]]),
            np.array([[.5*h*h],[h]]),np.diag([1e4,20.]),np.array([[.03]]))
        self.Pterminal=np.kron(terminal,np.eye(n))
        self.terminal_map=np.vstack([self.Sq[-n:],self.Sv[-n:]])
        H=(self.Sq.T@(self.Wq[:,None]*self.Sq)+self.Sv.T@(self.Wv[:,None]*self.Sv)
            +.03*np.eye(self.size)+self.slew_weight*self.D.T@self.D
            +self.terminal_map.T@self.Pterminal@self.terminal_map)
        P=sparse.triu(sparse.csc_matrix(2*H),format='csc')
        # Store all entries in each inertia block, including numerical zeros.
        self.A=sparse.vstack([sparse.csc_matrix(self.Sq),sparse.csc_matrix(self.Sv),
            sparse.kron(sparse.eye(N),sparse.csc_matrix(np.ones((n,n)))),
            sparse.eye(self.size)],format='csc')
        self.A.sort_indices()
        columns=np.repeat(np.arange(self.size),np.diff(self.A.indptr))
        self.mass_entries=np.flatnonzero((self.A.indices>=2*self.size)&(self.A.indices<3*self.size))
        self.mass_rows=(self.A.indices[self.mass_entries]-2*self.size)%n
        self.mass_cols=columns[self.mass_entries]%n
        self.solver=osqp.OSQP()
        self.solver.setup(P=P,q=np.zeros(self.size),A=self.A,
            l=np.full(4*self.size,-np.inf),u=np.full(4*self.size,np.inf),
            verbose=False,eps_abs=1e-5,eps_rel=1e-5,max_iter=3000,
            warm_starting=True,polishing=False)
        self.previous_acceleration=np.zeros(n)
        self.solve_count=0;self.solve_times=[];self.iterations=[];self.status=None
        self.last_prediction=None

    def solve(self,q,v,reference_q,reference_v,mass,bias):
        start=time.perf_counter();n=self.n;N=self.N
        base_q=(q+self.times[:,None]*v).ravel()
        base_v=np.tile(v,N)
        eq=base_q-np.asarray(reference_q).ravel()
        ev=base_v-np.asarray(reference_v).ravel()
        end_error=np.r_[eq[-n:],ev[-n:]]
        previous=np.r_[self.previous_acceleration,np.zeros(self.size-n)]
        linear=2*(self.Sq.T@(self.Wq*eq)+self.Sv.T@(self.Wv*ev)
            +self.terminal_map.T@self.Pterminal@end_error
            -self.slew_weight*self.D.T@previous)
        values=self.A.data.copy()
        values[self.mass_entries]=mass[self.mass_rows,self.mass_cols]
        limits=self.torque_limit
        lo=np.r_[np.tile(self.lower,N)-base_q-1e-6,
                 -self.velocity_limit-base_v,np.tile(-limits-bias,N),
                 np.full(self.size,-self.acceleration_limit)]
        hi=np.r_[np.tile(self.upper,N)-base_q+1e-6,
                 self.velocity_limit-base_v,np.tile(limits-bias,N),
                 np.full(self.size,self.acceleration_limit)]
        self.solver.update(q=linear,Ax=values,l=lo,u=hi)
        result=self.solver.solve(raise_error=False)
        self.status=result.info.status
        self.solve_count+=1;self.solve_times.append((time.perf_counter()-start)*1000)
        self.iterations.append(int(result.info.iter))
        if result.info.status_val not in (1,2) or result.x is None or not np.isfinite(result.x).all():
            raise MPCError(f'MPC QP failed: {self.status}; no PD fallback is used')
        # Independently verify feasibility; do not trust a status flag alone.
        predicted_q=base_q+self.Sq@result.x;predicted_v=base_v+self.Sv@result.x
        torques=(result.x.reshape(N,n)@mass.T+bias)
        if (np.max(abs(torques))>limits+.02 or np.max(abs(predicted_v))>self.velocity_limit+.002
            or np.max(abs(result.x))>self.acceleration_limit+.002
            or np.any(predicted_q<np.tile(self.lower,N)-2e-4)
            or np.any(predicted_q>np.tile(self.upper,N)+2e-4)):
            raise MPCError('MPC returned a constraint violation')
        self.last_prediction={'q':predicted_q.reshape(N,n),'v':predicted_v.reshape(N,n),
                              'acceleration':result.x.reshape(N,n),'torque':torques}
        self.previous_acceleration=result.x[:n].copy()
        return self.previous_acceleration.copy()

    def metrics(self):
        times=np.asarray(self.solve_times)
        return {'type':'inverse_dynamics_joint_mpc','horizon_steps':self.N,
            'prediction_step_s':self.dt,'horizon_s':self.N*self.dt,
            'solve_count':self.solve_count,'solve_median_ms':None if not len(times) else float(np.median(times)),
            'solve_p95_ms':None if not len(times) else float(np.percentile(times,95)),
            'solve_max_ms':None if not len(times) else float(times.max()),
            'last_status':self.status,'torque_limit_Nm':self.torque_limit,
            'velocity_limit_rad_s':self.velocity_limit,'acceleration_limit_rad_s2':self.acceleration_limit}
