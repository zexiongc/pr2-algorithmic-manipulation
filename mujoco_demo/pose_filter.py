"""Hand-relative pose error-state Kalman filter and no-slip innovation monitor.

The six error coordinates are translation and a left SO(3) rotation error in
hand coordinates. Hand motion is known input, not an independent pose sensor.
A fixed post-grasp anchor prevents filter adaptation from hiding gradual slip.
Alerts indicate suspected slip, not proof against persistent vision bias.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation
from scipy.stats import chi2


def transform(position,rotation):
    T=np.eye(4);T[:3,:3]=rotation;T[:3,3]=position
    return T


def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def left_jacobian(v):
    angle=np.linalg.norm(v);K=skew(v)
    if angle<1e-6:return np.eye(3)+.5*K+K@K/6
    return np.eye(3)+(1-np.cos(angle))/angle**2*K+(angle-np.sin(angle))/angle**3*(K@K)


@dataclass
class PoseEstimate:
    center: np.ndarray
    rotation: np.ndarray
    diagnostics: dict


class AttachmentPoseFilter:
    def __init__(self, *, yaw_observable=True, symmetry_order=2, persistence=2):
        self.yaw_observable=bool(yaw_observable);self.symmetry_order=symmetry_order
        self.persistence=int(persistence)
        self.Q=np.diag([.0004**2]*3+[np.deg2rad(.25)**2]*3)
        self.floor=np.array([.0005**2]*3+[np.deg2rad(.3)**2]*3)
        self.reset()

    def reset(self):
        self.p=None;self.R=None;self.P=None;self.time=None;self.last_update=None
        self.anchor=None;self.anchor_covariance=None;self.anchor_time=None
        self.last_accepted=None
        self.bootstrap=0;self.streak=0;self.candidate=None;self.event_id=0;self.latched=False;self.event_time=None
        self.anchor_forces=None;self.anchor_jaws=None

    def predict_to(self,timestamp):
        if self.P is None:raise ValueError('Pose filter has no initial observation')
        t=float(timestamp)
        if not np.isfinite(t):raise ValueError('Nonfinite pose timestamp')
        if self.time is not None:
            if t<self.time-1e-9:raise ValueError('Out-of-order pose timestamp')
            self.P=self.P+self.Q*max(0.,t-self.time)
        self.time=t

    def world_pose(self,hand):
        if self.p is None:raise ValueError('Pose filter has no initial observation')
        return hand[:3,3]+hand[:3,:3]@self.p,hand[:3,:3]@self.R

    def _projection(self,R):
        if self.yaw_observable:return np.eye(6)
        # A cylinder's spin about its own axis is geometrically unobservable.
        axis=R[:,2];helper=np.eye(3)[np.argmin(abs(axis))]
        first=np.cross(axis,helper);first/=np.linalg.norm(first)
        second=np.cross(axis,first)
        H=np.zeros((5,6));H[:3,:3]=np.eye(3);H[3:,3:]=np.vstack([first,second])
        return H

    def _residual(self,p,R,reference_p,reference_R):
        if self.yaw_observable:
            angular=Rotation.from_matrix(R@reference_R.T).as_rotvec()
        else:
            # S2 axis innovation: arbitrary spin must not contaminate tilt
            # through the nonlinear SO(3) logarithm.
            a,b=reference_R[:,2],R[:,2];cross=np.cross(a,b)
            sine=np.linalg.norm(cross);cosine=float(np.clip(a@b,-1.,1.))
            if sine>1e-8:angular=cross/sine*np.arctan2(sine,cosine)
            elif cosine>0:angular=np.zeros(3)
            else:
                perpendicular=np.cross(a,np.eye(3)[np.argmin(abs(a))])
                angular=np.pi*perpendicular/np.linalg.norm(perpendicular)
        return np.r_[p-reference_p,angular]

    def _canonical_rotation(self,R,reference=None):
        if not self.yaw_observable or self.symmetry_order<=1:return R
        choices=[R@Rotation.from_euler('z',2*np.pi*k/self.symmetry_order).as_matrix()
                 for k in range(self.symmetry_order)]
        reference=self.R if reference is None else reference
        return min(choices,key=lambda q:np.linalg.norm(Rotation.from_matrix(q@reference.T).as_rotvec()))

    def _set_anchor(self,t,forces,jaws):
        self.anchor=(self.p.copy(),self.R.copy());self.anchor_covariance=self.P.copy();self.anchor_time=t
        self.anchor_forces=None if forces is None else np.array(forces).copy()
        self.anchor_jaws=None if jaws is None else np.array(jaws).copy()

    def observe(self,timestamp,hand,center,rotation,covariance_world, *, mode='held',forces=None,jaws=None):
        t=float(timestamp);center=np.asarray(center);rotation=np.asarray(rotation)
        if mode!='held':
            self.reset()
            return PoseEstimate(center.copy(),rotation.copy(),{'method':'inactive','mode':mode,
                'slip_suspected':False,'event_new':False,'measurement_used':True})
        if not (np.isfinite(t) and np.isfinite(hand).all() and np.isfinite(center).all() and np.isfinite(rotation).all()
                and np.isfinite(covariance_world).all()):raise ValueError('Nonfinite pose-filter input')
        G=block_diag(hand[:3,:3].T,hand[:3,:3].T)
        V=G@covariance_world@G.T
        z_p=hand[:3,:3].T@(center-hand[:3,3]);z_R=hand[:3,:3].T@rotation
        initial=self.p is None
        if initial:
            self.p=z_p.copy();self.R=z_R.copy();self.P=V.copy()
            if not self.yaw_observable:
                axis=self.R[:,2];self.P[3:,3:]+=np.pi**2*np.outer(axis,axis)
            self.time=t;self.last_update=t;self.last_accepted=t;self.bootstrap=1
        else:self.predict_to(t)
        z_R=self._canonical_rotation(z_R)
        H=self._projection(self.R);dof=len(H)
        r=self._residual(z_p,z_R,self.p,self.R);y=H@r
        W=H@V@H.T;S=H@self.P@H.T+W
        nis=float(y@np.linalg.solve(S,y));threshold=float(chi2.ppf(.99,dof))
        duplicate=not initial and t-self.last_update<.05-1e-9
        anchor_nis=None;position_change=0.;rotation_change=0.;event_new=False
        evidence={'force_drop':False,'jaw_change':False}
        used=initial;status='initializing'
        if self.anchor is not None:
            ap,aR=self.anchor
            AH=self._projection(aR)
            ar=self._residual(z_p,z_R,ap,aR);ay=AH@ar
            AS=AH@(self.anchor_covariance+self.Q*min(max(0.,t-self.anchor_time),1.))@AH.T+AH@V@AH.T
            anchor_nis=float(ay@np.linalg.solve(AS,ay))
            position_change=float(np.linalg.norm(ar[:3]))
            rotation_change=float(np.rad2deg(np.linalg.norm(AH[3:,3:]@ar[3:])))
            if self.anchor_forces is not None and forces is not None:
                evidence['force_drop']=bool(np.any(np.asarray(forces)<.6*np.maximum(self.anchor_forces,.5)))
            if self.anchor_jaws is not None and jaws is not None:
                evidence['jaw_change']=bool(np.max(abs(np.asarray(jaws)-self.anchor_jaws))>.03)
            large=anchor_nis>threshold and (position_change>.004 or rotation_change>3.)
            if not duplicate:
                consistent=True
                if self.candidate is not None:
                    cp,cR=self.candidate
                    candidate_R=self._canonical_rotation(z_R,cR)
                    change=self._residual(z_p,candidate_R,cp,cR)
                    CH=self._projection(cR)
                    consistent=(np.linalg.norm(change[:3])<.012 and
                        np.linalg.norm(CH[3:,3:]@change[3:])<np.deg2rad(8))
                if large:
                    self.streak=self.streak+1 if consistent else 1
                    self.candidate=(z_p.copy(),z_R.copy())
                else:self.streak=0;self.candidate=None
                if self.streak>=self.persistence and not self.latched:
                    self.latched=True;self.event_id+=1;self.event_time=t;event_new=True
        if duplicate:status='duplicate'
        elif not initial:
            self.last_update=t
            gate=float(chi2.ppf(.9999,dof))
            if nis>gate and not (self.anchor is not None and self.streak>=self.persistence):
                status='measurement_rejected';used=False
            elif nis>gate:
                # Persistent, coherent change: relocalize the filter, but retain
                # the old detection anchor so the event is not silently erased.
                if self.yaw_observable:self.p=z_p.copy();self.R=z_R.copy();self.P=V.copy()
                else:
                    correction=H.T@y;self.p+=correction[:3]
                    self.R=Rotation.from_rotvec(correction[3:]).as_matrix()@self.R
                    null=np.eye(6)-H.T@H
                    self.P=V+null@self.P@null.T
                used=True;status='pose_change_accepted'
            else:
                if self.anchor is not None and self.streak>=self.persistence:
                    # The no-slip process model is no longer reliable. Increase
                    # uncertainty to track the changed attachment without
                    # moving the separate detection anchor.
                    self.P=self.P+3*V
                    S=H@self.P@H.T+W
                K=np.linalg.solve(S,H@self.P).T;delta=K@y
                self.p+=delta[:3];self.R=Rotation.from_rotvec(delta[3:]).as_matrix()@self.R
                I=np.eye(6)-K@H
                self.P=I@self.P@I.T+K@W@K.T
                J=block_diag(np.eye(3),left_jacobian(delta[3:]));self.P=J@self.P@J.T
                used=True;status='tracking'
            if used:
                self.last_accepted=t
                self.bootstrap+=1
                self.P=.5*(self.P+self.P.T)
                self.P+=np.diag(np.maximum(self.floor-np.diag(self.P),0.))
                if not self.yaw_observable:
                    axis=self.R[:,2];B=np.eye(3)-np.outer(axis,axis)
                    # Keep unobservable spin covariance separate from the
                    # two small-error tilt coordinates after resetting R.
                    self.P[:3,3:]=self.P[:3,3:]@B
                    self.P[3:,:3]=self.P[:3,3:].T
                    self.P[3:,3:]=B@self.P[3:,3:]@B+np.pi**2*np.outer(axis,axis)
                if self.anchor is None and self.bootstrap>=3:self._set_anchor(t,forces,jaws)
        if self.latched:status='slip_suspected'
        world_p,world_R=self.world_pose(hand)
        F=block_diag(hand[:3,:3],hand[:3,:3]);world_cov=F@self.P@F.T
        diagnostics={'method':'relative_pose_error_state_ekf','mode':mode,'source_time_s':t,
            'status':status,'armed':self.anchor is not None,'measurement_used':used,
            'last_measurement_time_s':self.last_accepted,'anchor_time_s':self.anchor_time,
            'innovation':r.tolist(),'nis':nis,'anchor_nis':anchor_nis,'nis_threshold':threshold,'dof':dof,
            'persistence_count':self.streak,'slip_suspected':self.latched,'event_new':event_new,
            'event_id':self.event_id,'event_time_s':self.event_time,'translation_change_m':position_change,
            'observable_rotation_change_deg':rotation_change,'yaw_observable':self.yaw_observable,
            'contact_evidence':evidence,'covariance_relative':self.P.tolist(),
            'covariance_world':world_cov.tolist(),'raw_center_m':center.tolist(),
            'raw_rotation_world':rotation.tolist()}
        return PoseEstimate(world_p,world_R,diagnostics)


def measurement_covariance(registration_error,point_count, *, yaw_observable=True,section=None):
    """Conservative heuristic noise, not a calibrated camera covariance model."""
    residual=0. if registration_error is None else float(registration_error)
    scale=max(1.,1500/max(1,point_count))
    position=np.sqrt(.002**2+residual**2)
    angle=np.deg2rad(1.5 if section is not None else 2.)
    return scale*np.diag([position**2]*3+[angle**2]*3)
