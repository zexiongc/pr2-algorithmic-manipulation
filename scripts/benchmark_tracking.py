"""Run from the repository root with: python -m scripts.benchmark_tracking"""
import json
from pathlib import Path
import numpy as np
from mujoco_demo.demo import load_sim
from mujoco_demo.controller import ArmController

_,model,data=load_sim();controller=ArmController(model,data)
initial=controller.arm_q();amp=np.array([.05,.04,.04,.03,.03,.02,.02])
frequency=np.array([.3,.35,.4,.45,.5,.55,.6]);omega=2*np.pi*frequency
class Reference:
    def sample(self,t):return initial+amp*np.sin(omega*t),amp*omega*np.cos(omega*t)
reference=Reference();records=[]
for _ in range(4000):
    controller.track(reference,data.time);controller.step()
    desired,_=reference.sample(data.time)
    records.append(np.r_[data.time,desired,controller.arm_q(),data.ctrl[controller.arm_act]])
a=np.array(records);error=a[:,8:15]-a[:,1:8];steady=error[a[:,0]>.5]
out=Path('outputs')/'tracking_benchmark';out.mkdir(parents=True,exist_ok=True)
summary={'scenario':'seven simultaneous sinusoidal joint references; noiseless MuJoCo state feedback',
    'duration_s':4.,'transient_excluded_s':.5,'amplitude_rad':amp.tolist(),'frequency_hz':frequency.tolist(),
    'joint_position_rmse_rad':np.sqrt(np.mean(steady**2,axis=0)).tolist(),
    'all_joint_rmse_rad':float(np.sqrt(np.mean(steady**2))),'steady_max_abs_error_rad':float(abs(steady).max()),
    'including_transient_max_abs_error_rad':float(abs(error).max()),
    'max_abs_motor_torque_Nm':float(abs(a[:,15:]).max()),'mpc':controller.mpc.metrics()}
(out/'tracking_benchmark.json').write_text(json.dumps(summary,indent=2))
np.savetxt(out/'tracking_benchmark.csv',a,delimiter=',',header=','.join(['time_s']+[f'q_ref_{i}' for i in range(7)]+[f'q_actual_{i}' for i in range(7)]+[f'torque_{i}' for i in range(7)]),comments='')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True,layout='constrained')
axes[0].plot(a[:,0],a[:,1],color='black',ls='--',label='Joint 1 reference')
axes[0].plot(a[:,0],a[:,8],color='#147d92',label='Joint 1 actual')
axes[0].set_ylabel('Position (rad)');axes[0].legend();axes[0].grid(alpha=.2)
axes[1].plot(a[:,0],error*1000,lw=.8)
axes[1].set_ylabel('All joint errors (mrad)');axes[1].set_xlabel('Simulation time (s)');axes[1].grid(alpha=.2)
fig.suptitle('MPC tracking of seven simultaneous joint trajectories')
fig.savefig(out/'tracking_benchmark.png',dpi=160);plt.close(fig)
print(json.dumps(summary,indent=2))
