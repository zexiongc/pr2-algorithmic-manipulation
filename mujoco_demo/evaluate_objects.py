"""Run reproducible physical object trials and retain successes and failures.

MUJOCO_GL=egl python -m mujoco_demo.evaluate_objects --seeds 5 12
"""
import argparse
import csv
import json
from pathlib import Path

from .demo import run
from .objects import FAMILIES


def evaluate(objects, seeds, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for family in objects:
        for seed in seeds:
            path=output/f'{family}_{seed}.json'
            row={'family':family,'seed':seed,'success':False,'report':str(path),'error':None}
            try:
                result=run(gui=False,online=True,object_kind=family,seed=seed,report=path)
                row.update({key:result[key] for key in ('success','xy_error_m','height_error_m',
                    'orientation_error_deg','duration_sim_s','wall_elapsed_s')})
                valid=[f['processing_ms'] for f in result['perception']['frames'] if f['error'] is None]
                import numpy as np
                row['perception_median_ms']=float(np.median(valid))
                row['perception_p95_ms']=float(np.percentile(valid,95))
            except Exception as error:
                row['error']=f'{type(error).__name__}: {error}'
                if path.exists():
                    failed=json.loads(path.read_text())
                    for key in ('xy_error_m','height_error_m','orientation_error_deg','duration_sim_s','wall_elapsed_s'):
                        if key in failed:row[key]=failed[key]
            rows.append(row)
            summary={'trials':len(rows),'successes':sum(r['success'] for r in rows),'results':rows}
            (output/'summary.json').write_text(json.dumps(summary,indent=2))
            fields=list(dict.fromkeys(key for record in rows for key in record))
            with (output/'summary.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objects',nargs='+',choices=FAMILIES,default=list(FAMILIES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[5])
    parser.add_argument('--out',default='outputs/evaluation')
    args=parser.parse_args()
    result=evaluate(args.objects,args.seeds,args.out)
    print(f"Physical object trials: {result['successes']}/{result['trials']} succeeded",flush=True)
    if result['successes']!=result['trials']:raise SystemExit(1)


if __name__=='__main__':main()
