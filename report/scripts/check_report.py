"""Check the actual TeX build, cross references, figures, and measured numbers."""
from pathlib import Path
import hashlib,json,re,subprocess
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'main.tex').read_text()
clean='\n'.join(re.split(r'(?<!\\)%',line)[0] for line in source.splitlines())
stack=[]
for m in re.finditer(r'\\(begin|end)\{([^}]+)\}',clean):
    action,env=m.groups()
    if action=='begin':stack.append(env)
    else:assert stack and stack.pop()==env,f'Mismatched {env}'
assert not stack
labels=re.findall(r'\\label\{([^}]+)\}',clean)
assert len(labels)==len(set(labels))
for name in re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',clean):assert name in labels,name
bib=set(re.findall(r'\\bibitem\{([^}]+)\}',clean))
for group in re.findall(r'\\cite\{([^}]+)\}',clean):
    assert all(k.strip() in bib for k in group.split(','))
figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',clean)
assert len(figures)==7
assert all((ROOT/'figures'/name).exists() for name in figures)
log=(ROOT/'build/main.log').read_text()
assert not re.search(r'^!|Overfull|undefined references|undefined on input|Citation .* undefined',log,re.M)
page=re.search(r'Output written on .*\((\d+) pages,',log)
assert page,'Missing successful TeX build'
r=json.loads((ROOT/'data/showcase_trace.json').read_text())
assert r['success'] and r['xy_error_m']<.02 and r['orientation_error_deg']<8
assert all(p['method']=='bidirectional_rrt' for p in r['motion_plans'])
assert r['arm_controller']['type']=='inverse_dynamics_joint_mpc'
# Recompute the recorded slip audit from independent hand/object ground truth.
event=r['slip_events'][0];samples=r['samples']
def relative(sample):
    H=np.array(sample['ee_rotation']).reshape(3,3)
    O=Rotation.from_quat(sample['cup_quat'],scalar_first=True).as_matrix()
    return H.T@(np.array(sample['cup_pos'])-sample['ee_pos']),H.T@O
a0=min(samples,key=lambda s:abs(s['time']-event['anchor_time_s']))
a1=min(samples,key=lambda s:abs(s['time']-event['event_time_s']))
p0,R0=relative(a0);p1,R1=relative(a1)
audit=json.loads((ROOT/'data/showcase_truth_audit.json').read_text())
assert abs(np.linalg.norm(p1-p0)*1000-audit['actual_translation_change_mm'])<1e-8
assert abs(np.linalg.norm(Rotation.from_matrix(R1@R0.T).as_rotvec())*180/np.pi-audit['actual_rotation_change_deg'])<1e-8
peak=max(max(s['forces']) for s in samples)
assert abs(peak-35.32327181976125)<1e-8
f=json.loads((ROOT/'data/system_validation.json').read_text())
assert len(f['results'])==4 and all(x['success'] for x in f['results'])
a=np.loadtxt(ROOT/'data/tracking_trace.csv',delimiter=',',skiprows=1)
mpc=json.loads((ROOT/'data/tracking_trace_metrics.json').read_text())
rmse=float(np.sqrt(np.mean((a[a[:,0]>.5,8:15]-a[a[:,0]>.5,1:8])**2)))
assert abs(rmse-mpc['all_joint_rmse_rad'])<1e-12
s=np.loadtxt(ROOT/'data/slip_trace.csv',delimiter=',',skiprows=1)
metric=json.loads((ROOT/'data/slip_trace_metrics.json').read_text())
events=s[(s[:,8]>.5)&(np.r_[0,s[:-1,8]]<.5),0]
assert np.allclose(events,metric['event_times_s'])
result={'tex_compilation':'passed','pages':int(page.group(1)),'figures':len(figures),
    'cross_references':'resolved','overfull_boxes':0,'family_trials_verified':4,
    'recorded_motion_plans_verified':len(r['motion_plans']),
    'tracking_rmse_recomputed_rad':rmse,'synthetic_event_times_recomputed_s':events.tolist(),
    'main_tex_sha256':hashlib.sha256((ROOT/'main.tex').read_bytes()).hexdigest(),
    'main_pdf_sha256':hashlib.sha256((ROOT/'build/main.pdf').read_bytes()).hexdigest(),
    'note':'Numerical/structural checks supplement visual page inspection. Existing physical test results are identified separately; this report update does not rerun those trials.'}
(ROOT/'data/report_checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
