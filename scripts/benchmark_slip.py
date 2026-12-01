"""Run from the repository root with: python -m scripts.benchmark_slip"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from mujoco_demo.pose_filter import AttachmentPoseFilter,transform

rng=np.random.default_rng(24);filter=AttachmentPoseFilter()
relative=transform(np.array([.03,0.,-.09]),Rotation.from_euler('x',.2).as_matrix())
covariance=np.diag([.001**2]*3+[np.deg2rad(.5)**2]*3)
rows=[];raw_error=[];filtered_error=[];events=[];slip_time=5.;outlier_time=1.5
for k in range(201):
 t=k*.05
 H=transform(np.array([.4+.04*np.sin(t),.2+.02*np.cos(t),1.+.005*t]),
             Rotation.from_euler('zy',[.2*t,.1*np.sin(t)]).as_matrix())
 truth_relative=relative.copy()
 if t>=slip_time:
  truth_relative[:3,3]+=[.015,0,0]
  truth_relative[:3,:3]=Rotation.from_euler('z',15,degrees=True).as_matrix()@relative[:3,:3]
 truth=H@truth_relative
 z=truth[:3,3]+rng.normal(0,.001,3)
 R=Rotation.from_rotvec(rng.normal(0,np.deg2rad(.5),3)).as_matrix()@truth[:3,:3]
 if abs(t-outlier_time)<1e-8:
  z+=H[:3,:3]@np.array([.05,0.,0.])
  R=H[:3,:3]@Rotation.from_euler('z',30,degrees=True).as_matrix()@H[:3,:3].T@R
 estimate=filter.observe(t,H,z,R,covariance,forces=[6.,6.],jaws=[.1,.1])
 d=estimate.diagnostics
 raw_relative=H[:3,:3].T@(z-H[:3,3]);fused_relative=H[:3,:3].T@(estimate.center-H[:3,3])
 if d['event_new']:events.append(t)
 rows.append([t,t+.2,(truth_relative[0,3]-relative[0,3])*1000,
  (raw_relative[0]-relative[0,3])*1000,(fused_relative[0]-relative[0,3])*1000,
  d['nis'],np.nan if d['anchor_nis'] is None else d['anchor_nis'],d['nis_threshold'],
  float(d['slip_suspected']),float(d['measurement_used']),np.sqrt(np.trace(filter.P[:3,:3])/3)*1000])
 if .5<t<slip_time and abs(t-outlier_time)>.001:
  raw_error.append(z-truth[:3,3]);filtered_error.append(estimate.center-truth[:3,3])
a=np.array(rows);out=Path('outputs')/'slip_benchmark';out.mkdir(parents=True,exist_ok=True)
summary={'scenario':'synthetic capture-time poses, known hand motion, one camera outlier and one persistent relative-pose jump',
 'source_period_s':.05,'delivery_delay_s':.2,'delay_handling':'Capture-time hand pose is paired with each delayed measurement.',
 'measurement_position_sigma_m':.001,'measurement_rotation_sigma_deg':.5,
 'slip_start_s':slip_time,'single_outlier_s':outlier_time,'event_times_s':events,
 'false_events_before_slip':sum(t<slip_time for t in events),
 'source_time_confirmation_latency_s':None if not any(t>=slip_time for t in events) else min(t for t in events if t>=slip_time)-slip_time,
 'delivery_latency_including_modeled_delay_s':None if not any(t>=slip_time for t in events) else min(t for t in events if t>=slip_time)+.2-slip_time,
 'no_slip_position_rmse_raw_m':float(np.sqrt(np.mean(np.array(raw_error)**2))),
 'no_slip_position_rmse_filtered_m':float(np.sqrt(np.mean(np.array(filtered_error)**2))),
 'rmse_note':'Per-component RMSE before slip, excluding first .5 s and the deliberately corrupted frame.',
 'scope':'A controlled synthetic trace, not a calibrated real-camera false-alarm probability.'}
(out/'synthetic_metrics.json').write_text(json.dumps(summary,indent=2))
np.savetxt(out/'synthetic_trace.csv',a,delimiter=',',comments='',header='source_time_s,delivery_time_s,true_delta_x_mm,raw_delta_x_mm,filtered_delta_x_mm,filter_nis,anchor_nis,threshold,slip_suspected,measurement_used,position_std_mm')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True,layout='constrained')
axes[0].plot(a[:,0],a[:,3],'.',ms=3,color='.65',label='Noisy camera measurement')
axes[0].plot(a[:,0],a[:,2],'k--',lw=1.2,label='True relative displacement')
axes[0].plot(a[:,0],a[:,4],color='#087e8b',lw=1.5,label='Kalman estimate')
axes[0].set_ylabel('Hand-relative change (mm)');axes[0].legend(fontsize=8,ncol=3)
axes[0].annotate('Single camera outlier',xy=(outlier_time,50),xytext=(2.1,42),arrowprops={'arrowstyle':'->'},fontsize=9)
axes[1].semilogy(a[:,0],np.maximum(a[:,5],1e-3),color='.5',label='Pre-update filter NIS')
axes[1].semilogy(a[:,0],np.maximum(a[:,6],1e-3),color='#bb4a25',label='Fixed-anchor detector NIS')
axes[1].plot(a[:,0],a[:,7],'k--',label='Chi-square threshold')
axes[1].set_ylabel('Innovation score');axes[1].legend(fontsize=8,ncol=3)
axes[2].plot(a[:,0],a[:,10],color='#087e8b',label='Position standard deviation')
axes[2].set_ylabel('Uncertainty (mm)');axes[2].set_xlabel('Measurement capture time (s)')
for axis in axes:
 axis.grid(alpha=.2);axis.axvline(slip_time,color='black',ls=':',lw=1)
 if events:axis.axvspan(events[0],a[-1,0],color='#e18b42',alpha=.12)
fig.suptitle('Kalman pose estimation and innovation-based suspected-slip detection\n20 Hz synthetic measurements; orange shading marks the latched alert')
fig.savefig(out/'synthetic_detection.png',dpi=160);plt.close(fig)
print(json.dumps(summary,indent=2))
