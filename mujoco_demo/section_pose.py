"""Observable cross-section yaw from an elliptical visible-surface model.

The model is fitted to the reference RGB-D cloud, not simulator geometry. It is
used only if residual and anisotropy make elliptical yaw informative. Other
shapes retain ordinary cloud registration.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .point_cloud import voxel_downsample
from .point_cloud_grasp import estimate_normals


def fit_section(points, frame):
    p,_=voxel_downsample(points,np.zeros_like(points,dtype=np.uint8),.0015)
    normals,curvature,planar=estimate_normals(p,(p.min(0)+p.max(0))/2)
    keep=(abs(normals@frame[:,2])<.25)&(curvature<.01)&(planar>.15)
    xy=p[keep]@frame[:,:2]
    if len(xy)<60:raise ValueError('Insufficient side surface for cross-section yaw')
    xy=xy[::max(1,len(xy)//1600)]
    origin=xy.mean(0);xy=xy-origin
    def residual(v):
        a,b=np.exp(v[2:4]);cs,sn=np.cos(v[4]),np.sin(v[4])
        d=xy-v[:2];u=d[:,0]*cs+d[:,1]*sn;w=-d[:,0]*sn+d[:,1]*cs
        return (np.sqrt((u/a)**2+(w/b)**2)-1)*min(a,b)
    best=None
    for angle in (0.,np.pi/4,np.pi/2,-np.pi/4):
        result=least_squares(residual,np.r_[np.zeros(2),np.log([.03,.03]),angle],
            bounds=([-.04,-.04,np.log(.01),np.log(.01),-10],
                    [.04,.04,np.log(.08),np.log(.08),10]),
            loss='soft_l1',f_scale=.0002,max_nfev=150)
        rms=float(np.sqrt(np.mean(residual(result.x)**2)))
        if best is None or rms<best[0]:best=(rms,result.x)
    rms,v=best;a,b=np.exp(v[2:4]);angle=v[4]
    if b>a:a,b=b,a;angle+=np.pi/2
    return {'angle_rad':float(angle),'major_radius_m':float(a),'minor_radius_m':float(b),
            'rms_m':rms,'aspect':float(a/b),'point_count':len(xy)}


def section_reference(points, frame):
    try:model=fit_section(points,frame)
    except ValueError:return None
    # A circle has no observable yaw; a box or taper is not an ellipse.
    return model if model['rms_m']<.00025 and model['aspect']>1.008 else None


def section_rotation(points, frame, reference):
    observed=fit_section(points,frame)
    if observed['rms_m']>.00035:
        raise ValueError('Cross-section yaw is obscured or inconsistent with the reference cloud')
    for key in ('major_radius_m','minor_radius_m'):
        if abs(observed[key]-reference[key])>.002:
            raise ValueError('Observed cross-section dimensions differ from the reference cloud')
    delta=observed['angle_rad']-reference['angle_rad']
    delta=.5*np.arctan2(np.sin(2*delta),np.cos(2*delta))
    return frame@Rotation.from_euler('z',delta).as_matrix()
