"""Regenerate report figures and measured tables from the included data.
Run from any directory: python report/scripts/make_figures.py
"""
from pathlib import Path
import json
import textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

REPORT=Path(__file__).resolve().parents[1]
DATA=REPORT/'data';FIG=REPORT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,
    'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
TEAL='#087e8b';BLUE='#2861a0';ORANGE='#c16a27';GRAY='#586575'
r=json.loads((DATA/'showcase_trace.json').read_text())
family=json.loads((DATA/'system_validation.json').read_text())
mpc=json.loads((DATA/'tracking_trace_metrics.json').read_text())
slip=json.loads((DATA/'slip_trace_metrics.json').read_text())

# A vector architecture diagram, with explicit rates and data ownership.
fig,ax=plt.subplots(figsize=(7.12,3.05));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis('off')
def box(x,y,w,h,title,detail,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.08',
        linewidth=.8,edgecolor=color,facecolor=color+'12'))
    ax.text(x+w/2,y+h*.72,textwrap.fill(title,24),ha='center',va='center',weight='bold',color=color,fontsize=7.1)
    ax.text(x+w/2,y+h*.28,textwrap.fill(detail,26 if w<3 else 48),ha='center',va='center',fontsize=6.1)
def arrow(a,b,text=None):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=9,color=GRAY,lw=.85))
    if text:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+.07,text,ha='center',fontsize=6.5,color=GRAY)
box(.1,2.9,2.15,.84,'RGB-D / point cloud','Virtual views; PCA normals',TEAL)
box(2.65,2.9,2.1,.84,'Grasp optimization','Friction-cone load LPs',TEAL)
box(5.15,2.9,2.1,.84,'Visual pose tracking','Trimmed ICP + support planes',TEAL)
box(7.75,2.9,2.15,.84,'Attachment EKF','Pose / uncertainty / slip alert',TEAL)
for a,b in [((2.25,3.32),(2.65,3.32)),((7.25,3.32),(7.75,3.32))]:arrow(a,b)
ax.plot([1.17,1.17,6.2],[3.74,3.94,3.94],color=GRAY,lw=.85)
arrow((6.2,3.94),(6.2,3.74))
box(.1,1.45,2.15,.84,'Task executive','Endpoint goals; pregrasp pause',BLUE)
box(2.65,1.45,2.1,.84,'Endpoint IK + Bi-RRT','Every arm movement; scratch state',BLUE)
box(5.15,1.45,2.1,.84,'Timed joint trajectory','Spline / checked quintic edges',BLUE)
box(7.75,1.45,2.15,.84,'MPC arm controller','100 Hz QP; 1 kHz torque map',BLUE)
for a,b in [((2.25,1.87),(2.65,1.87)),((4.75,1.87),(5.15,1.87)),((7.25,1.87),(7.75,1.87))]:arrow(a,b)
arrow((3.7,2.9),(3.7,2.29),'selected grasp')
ax.plot([8.83,8.83,1.17],[2.9,2.5,2.5],color=GRAY,lw=.85)
arrow((1.17,2.5),(1.17,2.29))
ax.text(6.8,2.61,'Pose + attachment feedback',ha='center',fontsize=6.2,color=GRAY)
box(.1,.08,2.15,.84,'Gripper force PI','Bilateral normal-force feedback',ORANGE)
box(2.65,.08,4.6,.84,'MuJoCo contact dynamics','1 ms integration; free object; no execution-time welds',ORANGE)
box(7.75,.08,2.15,.84,'Execution guards','Force / freshness / collision',ORANGE)
arrow((2.25,.5),(2.65,.5));arrow((7.25,.5),(7.75,.5))
arrow((8.83,1.45),(6.4,.92),'arm torques');arrow((1.17,1.45),(1.17,.92),'close / release')
fig.savefig(FIG/'architecture.pdf');plt.close(fig)

# Snapshot panels extracted from the existing GIF, preserving one-run provenance.
gif=REPORT.parents[0]/'docs/media/manipulation.gif'
if gif.exists():
    im=Image.open(gif)
    # Animation corresponds to 1.6 simulated seconds per video second.
    targets=[8.8,12.5,20.0,34.5,53.0,67.5]
    titles=['(a) Approach','(b) Pregrasp pause','(c) Force grasp',
            '(d) Transfer + reorientation','(e) Place upright','(f) Release + retreat']
    fig,axes=plt.subplots(2,3,figsize=(7.12,4.0),layout='constrained')
    for ax,t,title in zip(axes.flat,targets,titles):
        im.seek(min(im.n_frames-1,int(t/1.6*12)))
        frame=im.convert('RGB')
        # Remove presentation headers/footers; retain the actual scene and live zoom.
        ax.imshow(frame.crop((0,64,800,664)));ax.axis('off');ax.set_title(title,fontsize=8,pad=3)
    fig.savefig(FIG/'sequence.jpg',dpi=220);plt.close(fig)

# Selected contacts from the recorded cloud analysis; contact model schematic.
g=r['perception']['selected_cloud_grasp'];c=np.array(g['contacts_m']);n=np.array(g['inward_normals'])
fig,axes=plt.subplots(1,2,figsize=(7.12,2.45),layout='constrained')
ax=axes[0];origin=c.mean(axis=0);scale=1000
for i,color in enumerate([TEAL,ORANGE]):
    p=(c[i]-origin)*scale;direction=n[i];half=np.arctan(.8)
    angle=np.arctan2(direction[1],direction[0]);length=24
    for a in np.linspace(angle-half,angle+half,9):
        ax.plot([p[0],p[0]+length*np.cos(a)],[p[1],p[1]+length*np.sin(a)],color=color,lw=.7,alpha=.8)
    ax.scatter(p[0],p[1],color=color,s=28,zorder=4,label=f'Observed contact {i+1}')
ax.plot((c[:,0]-origin[0])*scale,(c[:,1]-origin[1])*scale,'--',color=GRAY,lw=1)
ax.set(xlabel='World x relative to grasp center (mm)',ylabel='World y offset (mm)',
    title='(a) Selected grasp: projected inward cones',xlim=(-44,44),ylim=(-28,28))
ax.set_aspect('equal',adjustable='box');ax.legend(fontsize=6.4,loc='lower center');ax.grid(alpha=.18)
ax=axes[1];mu=np.linspace(.25,1.1,100);mass=r['object']['mass_kg']
ax.plot(mu,mass*9.81/(2*mu),color=TEAL,label='Centered symmetric-pinch scale')
ax.axvline(.8,color=GRAY,ls=':',lw=1);ax.axhline(g['required_normal_force_N'],color=BLUE,ls='--',label='Selected cloud grasp LP score')
ax.axhline(6,color=ORANGE,lw=1.3,label='Commanded force target')
ax.set(xlabel='Assumed sliding friction coefficient',ylabel='Normal force per jaw (N)',
       title='(b) Static load scale and operating margin',ylim=(0,7))
ax.legend(fontsize=6.4);ax.grid(alpha=.18)
fig.savefig(FIG/'grasp.pdf');plt.close(fig)

# Real recorded contact and tracking diagnostics.
s=r['samples'];t=np.array([x['time'] for x in s]);forces=np.array([x['forces'] for x in s]);pos=np.array([x['cup_pos'] for x in s])
fig,axes=plt.subplots(3,1,figsize=(3.45,4.25),sharex=True,layout='constrained')
axes[0].plot(t,forces[:,0],color=TEAL,label='Jaw 1');axes[0].plot(t,forces[:,1],color=ORANGE,alpha=.8,label='Jaw 2')
ft=np.array([np.nan if x['force_target_N'] is None else x['force_target_N'] for x in s]);axes[0].plot(t,ft,'k--',lw=.8,label='Target')
axes[0].set_ylabel('Normal force (N)');axes[0].legend(fontsize=6,ncol=3)
axes[1].plot(t,np.array([x['arm_error'] for x in s])*1000,color=BLUE);axes[1].set_ylabel('Max joint error\n(mrad)')
axes[2].plot(t,pos[:,2],color=TEAL);axes[2].set_ylabel('Object height (m)');axes[2].set_xlabel('Simulation time (s)')
for ax in axes:
    ax.grid(alpha=.18)
    for event in [x for x in r['events'] if x['phase'] in ['5. force-controlled grasp','7. release and retreat']]:
        ax.axvline(event['time'],color=GRAY,ls=':',lw=.7)
fig.savefig(FIG/'execution.pdf');plt.close(fig)

# MPC reference tracking, with the matching raw joint trace.
a=np.loadtxt(DATA/'tracking_trace.csv',delimiter=',',skiprows=1);error=(a[:,8:15]-a[:,1:8])*1000
fig,axes=plt.subplots(2,1,figsize=(3.45,2.7),sharex=True,layout='constrained')
axes[0].plot(a[:,0],a[:,1],'k--',lw=1,label='Joint 1 reference');axes[0].plot(a[:,0],a[:,8],color=TEAL,lw=.9,label='Actual')
axes[0].set_ylabel('Angle (rad)');axes[0].legend(fontsize=6.2)
axes[1].plot(a[:,0],error,lw=.7);axes[1].set(xlabel='Simulation time (s)',ylabel='All joint errors\n(mrad)')
for ax in axes:ax.grid(alpha=.18)
fig.savefig(FIG/'mpc_tracking.pdf');plt.close(fig)

# Innovation detector, from the included synthetic trace.
a=np.loadtxt(DATA/'slip_trace.csv',delimiter=',',skiprows=1)
fig,axes=plt.subplots(3,1,figsize=(3.45,4.0),sharex=True,layout='constrained')
axes[0].plot(a[:,0],a[:,3],'.',ms=1.5,color='.65',label='Camera');axes[0].plot(a[:,0],a[:,2],'k--',lw=.9,label='Truth');axes[0].plot(a[:,0],a[:,4],color=TEAL,lw=1,label='EKF')
axes[0].set_ylabel('Relative x change\n(mm)');axes[0].legend(fontsize=6,ncol=3)
axes[1].semilogy(a[:,0],np.maximum(a[:,5],1e-3),color='.5',lw=.8,label='Filter NIS')
axes[1].semilogy(a[:,0],np.maximum(a[:,6],1e-3),color=ORANGE,lw=.9,label='Anchor NIS')
axes[1].plot(a[:,0],a[:,7],'k--',lw=.7,label='Threshold');axes[1].set_ylabel('Innovation score');axes[1].legend(fontsize=6)
axes[2].plot(a[:,0],a[:,10],color=TEAL,lw=1);axes[2].set(xlabel='Measurement capture time (s)',ylabel='Position std.\n(mm)')
for ax in axes:
    ax.axvline(5,color='black',ls=':',lw=.8);ax.axvspan(5.05,10,color=ORANGE,alpha=.12);ax.grid(alpha=.18)
fig.savefig(FIG/'slip.pdf');plt.close(fig)

# Asynchronous perception timings: actual frame samples, not additive exclusive categories.
fig,ax=plt.subplots(figsize=(3.45,2.1),layout='constrained')
for mode,color in [('search',BLUE),('held',TEAL),('released',ORANGE)]:
    frames=[f for f in r['perception']['frames'] if f['mode']==mode and f['error'] is None]
    ax.scatter([f['source_time_s'] for f in frames],[f['processing_ms'] for f in frames],s=8,color=color,label=mode,alpha=.8)
ax.set(xlabel='Snapshot capture time (simulation s)',ylabel='Worker processing (ms)');ax.legend(fontsize=6.5,ncol=3);ax.grid(alpha=.18)
fig.savefig(FIG/'perception_timing.pdf');plt.close(fig)

# Auto-generated LaTeX tables and scalar values prevent transcription drift.
lines=[]
for row in family['results']:
    name=row['family'].replace('_',' ')
    lines.append(f"{name.capitalize()} & {1000*row['xy_error_m']:.2f} & {row['orientation_error_deg']:.3f} & {row['duration_sim_s']:.1f} & {row['wall_elapsed_s']:.1f} \\\\")
(DATA/'family_rows.tex').write_text('\n'.join(lines)+'\n')
cam=[]
for mode in ['search','held','released']:
    samples=[f['processing_ms'] for f in r['perception']['frames'] if f['mode']==mode and f['error'] is None]
    cam.append(f"{mode.capitalize()} & {len(samples)} & {np.median(samples):.1f} & {np.percentile(samples,95):.1f} \\\\")
(DATA/'perception_rows.tex').write_text('\n'.join(cam)+'\n')
metrics={'ShowXY':1000*r['xy_error_m'],'ShowRot':r['orientation_error_deg'],
    'ShowSim':r['duration_sim_s'],'ShowWall':r['wall_elapsed_s'],
    'MPCMedian':mpc['mpc']['solve_median_ms'],'MPCPninetyfive':mpc['mpc']['solve_p95_ms'],
    'MPCMax':mpc['mpc']['solve_max_ms'],'TrackRMSE':1000*mpc['all_joint_rmse_rad']}
(DATA/'metrics.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+f'{v:.3f}'+'}' for k,v in metrics.items())+'\n')
print('Generated seven figures, two tables, and measured metric macros.')
