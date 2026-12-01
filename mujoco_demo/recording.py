"""Presentation overlays for recordings; never modify simulation state."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    """Use a system font when available, otherwise Pillow's bundled font."""
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype(name,size)
    except OSError:
        return ImageFont.load_default(size=size)


def phase_label(phase):
    if 'initialize' in phase:return 0,'Observe the scene','Online RGB-D reconstruction'
    if 'friction' in phase or 'plan left' in phase:return 0,'Choose a stable grasp','Point-cloud normals + friction-cone load support'
    if 'tracks approach' in phase:return 1,'Approach the object','Bi-RRT joint-space path / MPC torque tracking'
    if 'pregrasp' in phase:return 2,'Pause before contact','Hold the pregrasp pose with open jaws'
    if 'descend' in phase:return 2,'Move into grasp','Bi-RRT connects pregrasp to contact'
    if 'force-controlled' in phase:return 3,'Establish bilateral contact','Contact-force feedback controls both jaws'
    if 'lift' in phase:return 4,'Lift, relocate & reorient','MPC tracking / online pose and slip monitoring'
    if 'lower' in phase:return 5,'Place the object upright','Observed attachment / Bi-RRT placement'
    if 'release' in phase:return 6,'Release & retreat','Physical contact and gravity settle the object'
    return 6,'Check the settled result','Measure position, orientation and residual speed'


def annotate_frame(frame,sim):
    """Add phase, actual contact forces and a magnified live object crop."""
    width,height=frame.shape[1],frame.shape[0]
    canvas=Image.new('RGB',(width,height+128),'#101a2b')
    canvas.paste(Image.fromarray(frame),(0,64))
    draw=ImageDraw.Draw(canvas)
    draw.text((24,10),'PR2 / ALGORITHMIC MANIPULATION',font=font(23,True),fill='#f4f7fc')
    draw.text((24,39),'PERCEIVE   /   PLAN   /   CONTROL   /   ESTIMATE',font=font(12),fill='#7fd9ce')
    draw.text((width-155,24),f'SIM  {sim.data.time:05.1f} s',font=font(15),fill='#b7c9df')
    stage,title,subtitle=phase_label(sim.phase)
    bottom=height+64
    draw.text((24,bottom+9),title,font=font(20,True),fill='#ffffff')
    draw.text((24,bottom+36),subtitle,font=font(13),fill='#b7c9df')
    for k in range(7):
        x=width-173+k*22
        draw.rounded_rectangle((x,bottom+16,x+14,bottom+22),radius=3,
                               fill='#72e5cb' if k<=stage else '#30435b')
    forces=sim.ctrl.filtered_forces
    draw.text((width-170,bottom+36),f'Jaws {forces[0]:.1f} / {forces[1]:.1f} N',font=font(12),fill='#b7c9df')
    # Project the actual rendered object's center for a clearly labeled zoom.
    # The crop is presentation only; perception does not consume this image.
    cam=sim.model.camera('demo_cam').id
    local=sim.data.cam_xmat[cam].reshape(3,3).T@(sim.data.body('cup').xpos-sim.data.cam_xpos[cam])
    if local[2]<-.01:
        focal=height/(2*np.tan(np.deg2rad(sim.model.cam_fovy[cam])/2))
        u=width/2+focal*local[0]/-local[2];v=height/2-focal*local[1]/-local[2]
        r=48
        if r<u<width-r and r<v<height-r:
            crop=Image.fromarray(frame).crop((int(u)-r,int(v)-r,int(u)+r,int(v)+r))
            crop=crop.resize((160,160),Image.Resampling.LANCZOS)
            x,y=width-180,64+height-198
            canvas.paste(crop,(x,y+23))
            draw=ImageDraw.Draw(canvas)
            draw.rectangle((x-1,y,x+161,y+184),outline='#7fd9ce',width=2)
            draw.rectangle((x,y,x+160,y+22),fill='#101a2b')
            draw.text((x+8,y+4),'LIVE OBJECT / 1.7x',font=font(11,True),fill='#7fd9ce')
    return np.asarray(canvas)
