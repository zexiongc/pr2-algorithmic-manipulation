"""Record a physical run and make a palette-optimized GIF for the README."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import imageio_ffmpeg


def optimize_gif(video,output):
    output.parent.mkdir(parents=True,exist_ok=True)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix='pr2-palette-') as temp:
        palette=Path(temp)/'palette.png'
        common=[ffmpeg,'-hide_banner','-loglevel','error','-y']
        subprocess.run(common+['-i',str(video),'-vf',
            'fps=12,scale=800:-1:flags=lanczos,palettegen=max_colors=192:stats_mode=diff',
            '-frames:v','1',str(palette)],check=True)
        subprocess.run(common+['-i',str(video),'-i',str(palette),'-lavfi',
            'fps=12,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle',
            '-loop','0',str(output)],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=4179554139)
    parser.add_argument('--speed',type=float,default=1.6)
    parser.add_argument('--input',type=Path,help='Convert an existing MP4 without rerunning physics')
    parser.add_argument('--gif',type=Path,default=Path('docs/media/manipulation.gif'))
    args=parser.parse_args()
    if args.input:
        video=args.input
    else:
        video=Path('outputs/showcase.mp4');video.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run([sys.executable,'-m','mujoco_demo.demo','--no-gui','--gif',
            '--seed',str(args.seed),'--speed',str(args.speed),'--out',str(video),
            '--report',str(video.with_suffix('.json'))],check=True)
    optimize_gif(video,args.gif)
    report=video.with_suffix('.json')
    if report.exists():
        result=json.loads(report.read_text())
        # Preserve compact measured evidence, rather than committing a full trace.
        keys=['success','object','target_position_m','target_yaw_deg','xy_error_m',
              'orientation_error_deg','height_error_m','cup_speed_m_s','duration_sim_s',
              'wall_elapsed_s','arm_controller','motion_planner','motion_plans',
              'endpoint_feedback','slip_events']
        summary={k:result[k] for k in keys if k in result}
        summary['recording']={'source_video':video.name,'playback_speed':args.speed,
                              'note':'Actual execution; magnified object crop is presentation only.'}
        path=Path('docs/results/showcase.json');path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(summary,indent=2)+'\n')
    print(f'{args.gif}: {args.gif.stat().st_size/1e6:.1f} MB')


if __name__=='__main__':main()
