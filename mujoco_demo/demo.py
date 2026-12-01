"""Physical PR2 pick, reorient, and place for seeded random convex objects.

MUJOCO_GL=egl python -m mujoco_demo.demo [--no-gui] [--gif] [--speed 0.6]
Online RGB-D and friction processing are enabled by default; --analytic selects
known-cylinder grasp analysis without camera rendering; motion still uses Bi-RRT.
"""
from __future__ import annotations
import argparse
import json
import time
import tempfile
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .controller import ArmController
from .grasp import Grasp, analyze
from .planning import Planner, PlanningError
from .trajectory import Trajectory

ROOT=Path(__file__).resolve().parents[1]
SCENE=str(Path(__file__).resolve().parent/'assets'/'scene_pr2.xml')
TABLE_TOP_Z=.70
PLACE_XY=np.array([.36,.32])


def load_sim(scene=SCENE):
    model=mujoco.MjModel.from_xml_path(str(scene))
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    mujoco.mj_forward(model,data)
    return mujoco,model,data


def cloud_grasps(observation):
    candidates=[]
    for raw in observation.analysis['ranked_candidates']:
        required=raw['required_normal_force_N']
        if 2.5*required>8:continue
        R=np.array(raw['gripper_rotation_world'])
        # Side pinches must leave the flat end faces free for upright placement.
        if abs(R[:,1]@observation.rotation[:,2])>.10:continue
        g=Grasp(np.array(raw['contacts_m']),np.array(raw['inward_normals']),np.array(raw['center_m']),
                R,max(6.,2.5*required),required,float(np.rad2deg(np.arctan2(R[2,1],R[0,1]))),float(np.array(raw['center_m'])[1]-observation.center[1]))
        g.cloud_candidate=raw
        candidates.append(g)
    return candidates


def observed_support_height(observation, rotation):
    """Lowest reconstructed surface point after rotating the observed frame."""
    local=(observation.cloud.points-observation.center)@observation.rotation
    return float(-np.min((local@rotation.T)[:,2]))


def closest_task_rotation(actual,target,kind):
    if kind=='cylinder':
        cross=np.cross(actual[:,2],target[:,2]);sine=np.linalg.norm(cross)
        cosine=float(np.clip(actual[:,2]@target[:,2],-1,1))
        if sine<1e-8:
            return actual if cosine>0 else Rotation.from_rotvec(actual[:,0]*np.pi).as_matrix()@actual
        return Rotation.from_rotvec(cross/sine*np.arctan2(sine,cosine)).as_matrix()@actual
    candidates=[target@Rotation.from_euler('z',k*np.pi).as_matrix() for k in range(2)]
    return min(candidates,key=lambda R:np.linalg.norm(Rotation.from_matrix(R@actual.T).as_rotvec()))


def task_rotation_error(actual,target,kind):
    goal=closest_task_rotation(actual,target,kind)
    return float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(goal@actual.T).as_rotvec())))


def plan_pick(sim,candidates,observation=None):
    p=sim.planner;c=sim.ctrl
    online=observation is not None
    cup=observation.center if online else c.cup_pose()[0]
    p.sync(sim.data)
    chosen=None
    for g in candidates:
        # Pad center lies 8 mm beyond the tool site in the approach direction.
        grasp=g.center-.008*g.rotation[:,0]
        pre=grasp-.14*g.rotation[:,0]
        try:
            # Reject grasps whose attachment would put the palm/forearm
            # into the table when the cup is placed upright.
            turn=(Rotation.from_euler('z',np.deg2rad(sim.target_yaw)).as_matrix()@observation.rotation.T if online else
                  Rotation.from_euler('z',np.deg2rad(sim.target_yaw)).as_matrix()@Rotation.from_euler('x',-np.pi/2).as_matrix())
            final_R=turn@g.rotation
            ideal_offset=g.rotation.T@(cup-grasp)
            half_height=observation.half_length if online else .04
            place_ee=np.r_[sim.target_xy,TABLE_TOP_Z+half_height+.0005]-final_R@ideal_offset
            wrist_clearance=.055 if sim.object_spec.kind=="cylinder" else .060
            if online and place_ee[2]<TABLE_TOP_Z+wrist_clearance:
                raise PlanningError('Observed grasp leaves inadequate wrist/table placement clearance')
            p.ik(place_ee,final_R,c.arm_q(),attempts=40)
            qpre=p.ik(pre,g.rotation,c.arm_q())
            if online and sim.object_spec.kind!='cylinder' and not p.valid(qpre,margin=.003):
                raise PlanningError('Pregrasp needs 3 mm clearance to tolerate controller tracking error')
            path=p.joint_path(c.arm_q(),qpre)
            qgrasp=p.ik(grasp,g.rotation,qpre)
            descent=p.joint_path(qpre,qgrasp)
        except PlanningError as e:
            print(f'    rejected candidate: {e}',flush=True);continue
        chosen=g;break
    if chosen is None:raise PlanningError('No feasible friction-cone grasp with a safe approach')
    return g,grasp,pre,path,descent


class Simulation:
    def __init__(self, gui=True, record_gif=False, out_gif=None, speed=.6, online=True, object_kind="cylinder", seed=None, target_xy=None, target_yaw=90., stop_on_slip=False):
        if speed<=0:raise ValueError('speed must be positive')
        from .objects import sample_object, write_scene
        self.object_spec=sample_object(object_kind,seed)
        self.target_xy=np.array(PLACE_XY if target_xy is None else target_xy,dtype=float)
        self.target_yaw=float(target_yaw)
        if (self.target_xy.shape!=(2,) or not np.isfinite(self.target_xy).all() or
            not np.isfinite(self.target_yaw)):
            raise ValueError('Target position and yaw must be finite')
        radius=float(np.linalg.norm(self.object_spec.half_extents[:2]))
        if not (.15+radius<self.target_xy[0]<.95-radius and -.23+radius<self.target_xy[1]<.47-radius):
            raise ValueError('Target object footprint must lie inside the tabletop')
        if not online and self.object_spec.kind!='cylinder':
            raise ValueError('Non-cylinder objects require online point-cloud processing')
        self._scene_dir=tempfile.TemporaryDirectory(prefix='pr2-object-')
        self.scene=write_scene(self.object_spec,Path(self._scene_dir.name)/'scene.xml',self.target_xy,self.target_yaw)
        _,self.model,self.data=load_sim(self.scene)
        self.ctrl=ArmController(self.model,self.data)
        self.planner=Planner(self.model,self.data,self.ctrl)
        self.speed=speed
        self.viewer=None
        self.renderer=None
        self.writer=None
        self.frames=0
        self.next_frame=0.
        self.next_view=0.
        self.phase='initial'
        self.samples=[]
        self.events=[]
        self.motion_plans=[]
        self.endpoint_feedback=[]
        self.slip_events=[];self._seen_slip_events=set();self.stop_on_slip=bool(stop_on_slip)
        self.max_arm_error=0.
        self.require_grasp=False
        self.perception=None
        self.visual_observation=None
        self._last_perception_sequence=-2
        self._next_snapshot=0.
        self.selected_cloud_grasp=None
        self._next_perception_log=0.
        if online:
            from .online_perception import OnlinePerception
            self.perception=OnlinePerception(self.scene,
                width=640 if self.object_spec.kind!="cylinder" else 320,
                height=480 if self.object_spec.kind!="cylinder" else 240,mass=self.object_spec.mass,
                generic_object=self.object_spec.kind!="cylinder")
        if gui:
            from mujoco import viewer
            self.viewer=viewer.launch_passive(self.model,self.data)
            self.viewer.opt.geomgroup[5]=1  # goal overlay is excluded from RGB-D cameras
            self.viewer.cam.azimuth=145
            self.viewer.cam.elevation=-25
            self.viewer.cam.distance=2.0
            self.viewer.cam.lookat[:]=[.35,.12,.85]
        if record_gif:
            import imageio.v2 as imageio
            self.out_gif=Path(out_gif) if out_gif else Path.cwd()/'outputs'/('manipulation_online.gif' if online else 'manipulation_analytic.gif')
            self.out_gif.parent.mkdir(parents=True,exist_ok=True)
            self.model.vis.global_.offwidth=max(800,self.model.vis.global_.offwidth)
            self.model.vis.global_.offheight=max(600,self.model.vis.global_.offheight)
            self.renderer=mujoco.Renderer(self.model,height=600,width=800)
            self.render_option=mujoco.MjvOption();self.render_option.geomgroup[5]=1
            if self.out_gif.suffix.lower()=='.mp4':
                self.writer=imageio.get_writer(str(self.out_gif),fps=12*speed,codec='libx264',quality=8,macro_block_size=2)
            else:
                self.writer=imageio.get_writer(str(self.out_gif),mode='I',duration=1000/(12*speed),loop=0)
        self.wall_start=time.monotonic()
        self.sim_start=self.data.time

    def event(self,name):
        self.phase=name
        self.events.append({'phase':name,'time':float(self.data.time)})
        print(f'\n==> {name} (t={self.data.time:.1f}s)',flush=True)
        # Planning time does not count as animation time.
        self.wall_start=time.monotonic();self.sim_start=self.data.time

    def step(self):
        if self.viewer is not None and not self.viewer.is_running():raise KeyboardInterrupt
        self.ctrl.step()
        if self.perception is not None:
            if self.data.time>=self._next_snapshot:
                self.perception.submit(self.data,self.ee_transform(),self.ctrl.filtered_forces,
                                       self.data.qpos[self.ctrl.finger_qadr])
                self._next_snapshot=self.data.time+.5
            self.consume_perception()
        if self.require_grasp and min(self.ctrl.filtered_forces)<.5:
            raise RuntimeError(f'Grasp lost during {self.phase}; stopping arm trajectory')
        if not np.isfinite(self.data.qpos).all() or np.max(abs(self.data.qvel))>100:
            raise RuntimeError('Unstable dynamics; stopping')
        # Stop on robot-table penetration instead of forcing the arm through it.
        for c in self.data.contact:
            bodies=self.model.geom_bodyid[c.geom]
            if self.planner.table in bodies and any(self.model.body_rootid[b]==self.planner.robot for b in bodies) and c.dist<-.002:
                raise RuntimeError(f'Robot/table penetration during {self.phase}: {c.dist:.4f} m')
        self.max_arm_error=max(self.max_arm_error,float(np.max(abs(self.ctrl.goal-self.ctrl.arm_q()))))
        if self.data.time>=self.next_view:
            cp,cq=self.ctrl.cup_pose()
            self.samples.append({'time':float(self.data.time),'phase':self.phase,'cup_pos':cp.tolist(),'cup_quat':cq.tolist(),
                'forces':self.ctrl.contact_forces().tolist(),'arm_error':float(np.max(abs(self.ctrl.goal-self.ctrl.arm_q()))),
                'cup_speed':float(np.linalg.norm(self.data.qvel[-6:-3])),
                'ee_pos':self.data.site_xpos[self.ctrl.ee_site].tolist(),
                'ee_rotation':self.data.site_xmat[self.ctrl.ee_site].tolist(),
                'jaw_angles':self.data.qpos[self.ctrl.finger_qadr].tolist(),
                'force_target_N':self.ctrl.force_target,
                'visual_sequence':None if self.visual_observation is None else self.visual_observation.sequence,
                'visual_source_time_s':None if self.visual_observation is None else self.visual_observation.source_time,
                'visual_center_m':None if self.visual_observation is None else self.visual_observation.center.tolist(),
                'slip_suspected':False if self.visual_observation is None else bool((self.visual_observation.estimation or {}).get('slip_suspected',False))})
            self.next_view=self.data.time+1/30
            if self.viewer is not None:
                with self.viewer.lock():
                    self.draw_perception(self.viewer.user_scn)
                self.viewer.sync()
                delay=(self.data.time-self.sim_start)/self.speed-(time.monotonic()-self.wall_start)
                if delay>0:time.sleep(delay)
        if self.writer is not None and self.data.time>=self.next_frame:
            self.renderer.update_scene(self.data,camera='demo_cam',scene_option=self.render_option)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX]=False
            self.draw_perception(self.renderer.scene,append=True)
            from .recording import annotate_frame
            self.writer.append_data(annotate_frame(self.renderer.render(),self))
            self.frames+=1
            self.next_frame=self.data.time+1/12

    def ee_transform(self):
        pos,R=self.ctrl.ee_pose()
        T=np.eye(4);T[:3,:3]=R;T[:3,3]=pos
        return T

    def consume_perception(self):
        result=self.perception.latest()
        if result is None or result.sequence==self._last_perception_sequence:return
        self._last_perception_sequence=result.sequence
        if result.error:
            if result.sequence==-1:raise RuntimeError(result.error)
            return  # temporary occlusion; a freshness deadline prevents indefinite use
        self.visual_observation=result
        if result.source_time>=self._next_perception_log:
            selected=(result.analysis or {}).get('selected')
            force=None if selected is None else selected.get('required_normal_force_N')
            print(f'    [online {result.mode}] image t={result.source_time:.1f}s, points={0 if result.cloud is None else len(result.cloud.points)}, processing={result.processing_ms:.0f}ms, required={force}',flush=True)
            self._next_perception_log=result.source_time+5.
        estimation=result.estimation or {}
        if estimation.get('slip_suspected') and estimation.get('event_id',0)>0:
            key=(result.epoch,estimation['event_id'])
            if key not in self._seen_slip_events:
                self._seen_slip_events.add(key)
                event={'sequence':result.sequence,'epoch':result.epoch,'source_time_s':result.source_time,
                       **estimation}
                self.slip_events.append(event)
                print(f'    [SLIP SUSPECTED] translation={estimation["translation_change_m"]*1000:.1f} mm, '
                      f'rotation={estimation["observable_rotation_change_deg"]:.1f} deg, '
                      f'NIS={estimation["anchor_nis"]:.1f} > {estimation["nis_threshold"]:.1f}',flush=True)
        if self.stop_on_slip and self.require_grasp and estimation.get('slip_suspected'):
            raise RuntimeError('Suspected slip: innovation persistence guard stopped the trajectory; inspect the report')
        if result.mode=='held' and self.require_grasp:
            force=result.analysis['required_normal_force_N']
            if force is None or 2.5*force>8:
                raise RuntimeError('Live friction analysis cannot support the held load with the force margin')
            self.ctrl.force_target=max(6.,2.5*force)

    @staticmethod
    def observation_time(observation):
        estimation=observation.estimation or {}
        accepted=estimation.get('last_measurement_time_s',observation.source_time)
        return observation.source_time if accepted is None else min(observation.source_time,float(accepted))

    def wait_observation(self,minimum_time=None,timeout=15.):
        if self.perception is None:raise RuntimeError('Online perception is disabled')
        minimum_time=self.data.time if minimum_time is None else minimum_time
        self.perception.submit(self.data,self.ee_transform(),self.ctrl.filtered_forces,
                                       self.data.qpos[self.ctrl.finger_qadr])
        saved_velocity=self.ctrl.velocity.copy()
        saved_reference=self.ctrl.reference;saved_reference_time=self.ctrl.reference_time
        self.ctrl.set_hold()
        start=time.monotonic()
        try:
            while time.monotonic()-start<timeout:
                self.consume_perception()
                result=self.visual_observation
                if (result is not None and result.epoch==self.perception.epoch and
                    self.observation_time(result)>=minimum_time-1e-9 and self.data.time-self.observation_time(result)<2.5):
                    return result
                tick=time.monotonic();self.step()
                delay=self.ctrl.dt/self.speed-(time.monotonic()-tick)
                if delay>0:time.sleep(delay)
            last=self.perception.latest()
            raise RuntimeError('Timed out waiting for a fresh cloud/friction observation: '+str(None if last is None else last.error))
        finally:
            self.ctrl.velocity[:]=saved_velocity
            self.ctrl.reference=saved_reference;self.ctrl.reference_time=saved_reference_time
            self.ctrl._next_mpc=0.

    def draw_perception(self,scene,append=False):
        if not append:scene.ngeom=0
        observation=self.visual_observation
        if observation is None or observation.cloud is None:return
        points=observation.cloud.points
        shift=np.array([.14,0.,.12])  # separate diagnostic overlay; physical positions are unchanged
        def sphere(point,color,radius):
            if scene.ngeom>=scene.maxgeom:return
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([radius]*3),np.array(point)+shift,np.eye(3).ravel(),np.array(color,dtype=np.float32))
            scene.ngeom+=1
        def line(a,b,color,shifted=True):
            if scene.ngeom>=scene.maxgeom:return
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color,dtype=np.float32))
            mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.0007,np.array(a)+(shift if shifted else 0),np.array(b)+(shift if shifted else 0))
            scene.ngeom+=1
        for point in points[::max(1,len(points)//220)]:sphere(point,[.1,.8,1.,.8],.0014)
        center=points.mean(axis=0)
        line(center,center+shift,[.1,.8,1.,.6],shifted=False)
        if scene.ngeom<scene.maxgeom:
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_LABEL,np.zeros(3),center+shift+[0,0,.055],np.eye(3).ravel(),np.array([.1,.8,1.,1.],dtype=np.float32))
            g.label='RGB-D / friction'
            if observation.mode=='held' and observation.estimation:
                g.label+=' / KF'
                if observation.estimation.get('slip_suspected'):
                    g.label+=' / SLIP?';g.rgba[:]=[1.,.5,.1,1.]
            scene.ngeom+=1
        selected=(observation.analysis or {}).get('selected')
        if observation.mode=='search' and self.selected_cloud_grasp is not None:selected=self.selected_cloud_grasp
        if observation.mode=='released':selected=None
        if selected is not None:
            from .point_cloud_grasp import cone_lines
            for i,point in enumerate(selected['contacts_m']):sphere(point,([1,.8,.1,1] if i==0 else [.1,.5,1,1]),.004)
            for edge in cone_lines(selected,.8,.018):line(edge['a'],edge['b'],[.25,1.,.25,.7])
            line(*selected['contacts_m'],[.8,.3,1.,1.])

    def hold(self,seconds):
        self.ctrl.set_hold()
        for _ in range(round(seconds/self.ctrl.dt)):self.step()

    def execute(self,path,seconds):
        trajectory=Trajectory(path,seconds,self.planner)
        print(f'    planned {len(path)} knots; duration={trajectory.duration:.1f}s',flush=True)
        self.wall_start=time.monotonic();self.sim_start=self.data.time
        for t in np.arange(0,trajectory.duration,self.ctrl.dt):
            if self.perception is not None and (self.visual_observation is None or
                    self.data.time-self.observation_time(self.visual_observation)>3.):
                self.wait_observation()
            self.ctrl.track(trajectory,float(t))
            self.step()
        self.ctrl.set_hold(path[-1])
        self.hold(.4)
        error=np.max(abs(self.ctrl.arm_q()-path[-1]))
        if error>.025:raise RuntimeError(f'Arm tracking failed: {error:.3f} rad')

    def move_pose(self,position,rotation,seconds,connection,attempts=80):
        """IK defines only the goal; Bi-RRT plans every intermediate configuration."""
        p=self.planner;p.sync(self.data)
        goal=p.ik(position,rotation,self.ctrl.arm_q(),attempts=attempts)
        path=p.joint_path(self.ctrl.arm_q(),goal)
        self.record_plan(connection,path)
        self.execute(path,seconds)

    def record_plan(self,connection,path):
        self.motion_plans.append({'connection':connection,'method':self.planner.last_path_method,
                                 'waypoints':len(path),'carried_object_collision_check':self.planner.attachment is not None})
        print(f'    {connection}: {self.planner.last_path_method}, {len(path)} joint waypoints',flush=True)

    def correct_object_endpoint(self,target_center,target_rotation,max_attempts=3):
        """Correct object orientation at the endpoint using additional Bi-RRT moves.

        Position is set by the subsequent placement goal; intermediate lateral
        drift is not a new acceptance criterion.
        """
        for attempt in range(max_attempts+1):
            if self.perception is not None:
                observation=self.wait_observation()
                center,object_R=observation.center,observation.rotation
            else:
                center,q=self.ctrl.cup_pose()
                object_R=Rotation.from_quat(q,scalar_first=True).as_matrix()
            ee,hand_R=self.ctrl.ee_pose()
            offset=hand_R.T@(center-ee)
            relative=hand_R.T@object_R
            self.planner.attachment=(offset,relative)
            angular=task_rotation_error(object_R,target_rotation,self.object_spec.kind)
            distance=float(np.linalg.norm(center-target_center))
            self.endpoint_feedback.append({'attempt':attempt,'time_s':float(self.data.time),
                'position_error_m':distance,'orientation_error_deg':angular,
                'source':'point_cloud' if self.perception is not None else 'analytic_baseline'})
            print(f'    visual endpoint error: position={distance*1000:.1f} mm, orientation={angular:.2f} deg',flush=True)
            if angular<3.:return center,object_R
            if attempt==max_attempts:
                raise RuntimeError(f'Object orientation did not converge after {max_attempts} Bi-RRT corrections: {angular:.2f} deg')
            goal_object_R=closest_task_rotation(object_R,target_rotation,self.object_spec.kind)
            goal_hand_R=goal_object_R@relative.T
            self.move_pose(center-goal_hand_R@offset,goal_hand_R,6,
                           f'preplace_visual_correction_{attempt+1}')
            self.check_grasp()

    def check_grasp(self):
        forces=self.ctrl.filtered_forces.copy()
        if min(forces)<.5:raise RuntimeError(f'Bilateral grasp lost: {forces} N')
        return forces

    def close(self):
        if self.perception is not None:self.perception.close()
        if self.writer is not None:self.writer.close()
        if self.renderer is not None:self.renderer.close()
        if self.viewer is not None:self.viewer.close()
        self._scene_dir.cleanup()


def run(gui=True,record_gif=False,out_gif=None,speed=.6,scene_only=False,report=None,online=True,object_kind=None,seed=None,target_xy=None,target_yaw=90.,stop_on_slip=False):
    run_start=time.perf_counter()
    sim=Simulation(gui,record_gif,out_gif,speed,online=online,object_kind=object_kind or ("random" if online else "cylinder"),
                   seed=seed,target_xy=target_xy,target_yaw=target_yaw,stop_on_slip=stop_on_slip)
    c,p=sim.ctrl,sim.planner
    print(f'Object: {sim.object_spec.kind}, seed={sim.object_spec.seed}, '
          f'dimensions={np.round(2*sim.object_spec.half_extents,3)}, mass={sim.object_spec.mass:.3f} kg',flush=True)
    result=None
    try:
        sim.event('initialize / settle')
        sim.hold(1.5)
        if scene_only:
            if not gui:return None
            while sim.viewer.is_running():sim.step()
            return None
        sim.event('1. friction-cone grasp analysis')
        observation=None
        if online:
            observation=sim.wait_observation()
            cup=observation.center.copy()
            candidates=cloud_grasps(observation)
            if not candidates:raise PlanningError('No load-feasible observed contact pairs; analytic fallback is disabled')
        else:
            cup,_=c.cup_pose()
            candidates=analyze(cup)
        for g in candidates[:8]:
            print(f'    angle={g.angle:+.0f} deg offset={g.offset:+.3f} m; required normal={g.required_force:.2f} N/jaw',flush=True)
        if len(candidates)>8:print(f'    {len(candidates)} load-feasible candidates available for task feasibility checks',flush=True)
        sim.event('2. plan left-arm approach')
        g,grasp,pre,path,descent=plan_pick(sim,candidates,observation)
        for revision in range(3):
            if online:sim.selected_cloud_grasp=g.cloud_candidate
            print(f'    selected contacts={np.round(g.contacts,3).tolist()}; target force={g.normal_force:.1f} N/jaw',flush=True)
            sim.event('3. controller tracks approach trajectory')
            sim.record_plan('home_to_pregrasp',path)
            sim.execute(path,6)
            sim.event('4. pregrasp pause')
            sim.hold(2)
            if not online:break
            fresh=sim.wait_observation()
            shift=fresh.center-observation.center
            if np.linalg.norm(shift)>.003 or np.arccos(np.clip(fresh.rotation[:,2]@observation.rotation[:,2],-1,1))>np.deg2rad(3):
                observation=fresh
                candidates=cloud_grasps(observation)
                print('    object moved; replanning approach from a fresh cloud',flush=True)
                g,grasp,pre,path,descent=plan_pick(sim,candidates,observation)
                continue
            grasp=grasp+shift
            p.sync(sim.data)
            qgrasp=p.ik(grasp,g.rotation,c.arm_q())
            descent=p.joint_path(c.arm_q(),qgrasp)
            break
        else:
            raise PlanningError('Object did not stabilize after three cloud-based approach revisions')
        sim.event('descend to grasp')
        sim.record_plan('pregrasp_to_grasp',descent)
        sim.execute(descent,4)
        sim.event('5. force-controlled grasp')
        c.grasp(g.normal_force)
        sim.hold(2.5)
        forces=sim.check_grasp()
        print(f'    measured normal forces={np.round(forces,2)} N',flush=True)
        sim.require_grasp=True
        # Measure the grasp transform once. It is used in a separate planning
        # state only; no equality weld or runtime cup pose write is performed.
        ee,R=c.ee_pose()
        if online:
            sim.perception.lock_grasp(observation,g.cloud_candidate,sim.ee_transform())
            sim.visual_observation=None
            tracked=sim.wait_observation()
            cup,cupR=tracked.center,tracked.rotation
        else:
            cup,cupq=c.cup_pose()
            cupR=Rotation.from_quat(cupq,scalar_first=True).as_matrix()
        offset=R.T@(cup-ee);relative_R=R.T@cupR
        p.attachment=(offset,relative_R)
        sim.event('6. lift, relocate and reorient')
        lift_cup=cup+np.array([0,0,.21])
        lift_ee=lift_cup-R@offset
        sim.move_pose(lift_ee,R,5,'grasp_to_lift')
        sim.check_grasp()
        # Rotate the actual object frame into an upright world frame.
        # For the initial +90deg-X lying pose this is a -90deg-X roll.
        if online:
            tracked=sim.wait_observation()
            ee,R=c.ee_pose();cup=tracked.center
            offset=R.T@(cup-ee);relative_R=R.T@tracked.rotation
            p.attachment=(offset,relative_R)
            lift_cup=cup.copy()
        target_object_R=Rotation.from_euler('z',np.deg2rad(sim.target_yaw)).as_matrix()
        final_hand_R=target_object_R@relative_R.T
        preplace_center=np.r_[sim.target_xy,lift_cup[2]]
        preplace_ee=preplace_center-final_hand_R@offset
        sim.move_pose(preplace_ee,final_hand_R,15,'lift_to_preplace')
        sim.check_grasp()
        _,actual_R=sim.correct_object_endpoint(preplace_center,target_object_R)
        ee,R=c.ee_pose();offset=p.attachment[0]
        if actual_R[2,2]<np.cos(np.deg2rad(8)):raise RuntimeError('Cup slipped during reorientation')
        sim.event('lower upright object to table')
        ee,R=c.ee_pose()
        height=observation.half_length if online else .04
        if online and sim.object_spec.kind!='cylinder':
            height=observed_support_height(observation,actual_R)
        goal=np.r_[sim.target_xy,TABLE_TOP_Z+height+.0005]-R@offset
        sim.move_pose(goal,R,8,'preplace_to_place',attempts=120)
        sim.hold(.7)
        sim.event('7. release and retreat')
        sim.require_grasp=False
        c.open_gripper()
        if online:
            sim.perception.release();sim.visual_observation=None
        sim.hold(2)
        p.attachment=None
        ee,R=c.ee_pose()
        retreat=ee+np.array([0,0,.12])
        sim.move_pose(retreat,R,5,'place_to_retreat')
        sim.event('settled result')
        sim.hold(2)
        if online:sim.wait_observation()
        pos,quat=c.cup_pose()
        axis=sim.data.xmat[c.cup_body].reshape(3,3)[:,2]
        xy_error=float(np.linalg.norm(pos[:2]-sim.target_xy))
        tilt=float(np.rad2deg(np.arccos(np.clip(axis[2],-1,1))))
        cup_speed=float(np.linalg.norm(sim.data.qvel[-6:-3]))
        target_z=TABLE_TOP_Z+sim.object_spec.half_extents[2]
        height_error=float(abs(pos[2]-target_z))
        actual_rotation=Rotation.from_quat(quat,scalar_first=True).as_matrix()
        orientation_error=task_rotation_error(actual_rotation,
            Rotation.from_euler('z',np.deg2rad(sim.target_yaw)).as_matrix(),sim.object_spec.kind)
        success=xy_error<.02 and orientation_error<8 and height_error<.005 and cup_speed<.01
        result={'success':bool(success),'object':sim.object_spec.metadata(),
            'target_position_m':[*sim.target_xy,target_z],'height_error_m':height_error,'target_yaw_deg':sim.target_yaw,
            'orientation_error_deg':orientation_error,'position':pos.tolist(),'target_xy':sim.target_xy.tolist(),'xy_error_m':xy_error,
            'tilt_deg':tilt,'cup_speed_m_s':cup_speed,'max_arm_error_rad':sim.max_arm_error,'arm_controller':c.mpc.metrics(),'slip_events':sim.slip_events,
            'duration_sim_s':float(sim.data.time),'events':sim.events,'samples':sim.samples,'motion_plans':sim.motion_plans,'endpoint_feedback':sim.endpoint_feedback,
            'normal_force_target_N':g.normal_force,'friction_mu':.8,'required_normal_force_N':g.required_force,
                'wall_elapsed_s':time.perf_counter()-run_start,
                'motion_planner':'bidirectional_rrt_all_stages',
                'grasp_source':'online_point_cloud' if online else 'analytic_baseline'}
        if online:
            result['perception']={'mode':'online_cloud_and_friction','frames':sim.perception.history.copy(),
                                  'dropped_snapshots':sim.perception.dropped_snapshots,
                                  'selected_cloud_grasp':g.cloud_candidate,'initial_cloud_center_m':observation.center.tolist(),
                                  'initial_cloud_axis':observation.rotation[:,2].tolist(),
                                  'estimated_half_length_m':observation.half_length,
                                  'final_visual_center_m':sim.visual_observation.center.tolist()}
        if online:
            print(f'Online perception: {len(sim.perception.history)} updates; latest cloud age={sim.data.time-sim.visual_observation.source_time:.2f} s',flush=True)
        if report:
            Path(report).parent.mkdir(parents=True,exist_ok=True)
            Path(report).write_text(json.dumps(result,indent=2))
        print(f'\nPhysical result: success={success}, xy error={xy_error:.4f} m, tilt={tilt:.2f} deg, rotation error={orientation_error:.2f} deg, speed={cup_speed:.5f} m/s',flush=True)
        if not success:
            raise RuntimeError(f'Placement failed for {sim.object_spec.kind}, seed={sim.object_spec.seed}: '
                f'xy={xy_error*1000:.1f} mm (limit 20), rotation={orientation_error:.2f} deg (limit 8), '
                f'height={height_error*1000:.1f} mm (limit 5), speed={cup_speed:.4f} m/s (limit .01)')
        if sim.writer is not None:
            sim.writer.close();sim.writer=None
            sim.renderer.close();sim.renderer=None
            print(f'Recording saved to {sim.out_gif}',flush=True)
        if gui:
            print('Viewer open; controller continues holding the arm. Close to exit.',flush=True)
            sim.wall_start=time.monotonic();sim.sim_start=sim.data.time
            while sim.viewer.is_running():sim.step()
        return result
    except Exception as error:
        if report:
            Path(report).parent.mkdir(parents=True,exist_ok=True)
            failure={} if result is None else dict(result)
            failure.update({'success':False,'error':f'{type(error).__name__}: {error}',
                'object':sim.object_spec.metadata(),'events':sim.events,'samples':sim.samples,
                'motion_planner':'bidirectional_rrt_all_stages','motion_plans':sim.motion_plans,'endpoint_feedback':sim.endpoint_feedback,'slip_events':sim.slip_events,
                'last_qpos':sim.data.qpos.tolist(),'arm_controller':c.mpc.metrics(),
                'perception_frames':[] if sim.perception is None else sim.perception.history})
            Path(report).write_text(json.dumps(failure,indent=2))
        raise
    finally:sim.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    from .objects import FAMILIES
    parser.add_argument('--object',choices=('random','cylinder',*FAMILIES),default=None,help='Default: random convex object; analytic mode: cylinder')
    parser.add_argument('--target-xy',type=float,nargs=2,metavar=('X','Y'),help='Target tabletop position in metres (default .36 .32)')
    parser.add_argument('--target-yaw',type=float,default=90.,help='Yaw of upright target object, in degrees')
    parser.add_argument('--seed',type=int,help='Reproduce the same object geometry, mass and color')
    parser.add_argument('--analytic',action='store_true',help='Use known-cylinder grasp analysis without online rendering; all arm paths still use Bi-RRT')
    parser.add_argument('--no-gui',action='store_true')
    parser.add_argument('--gif',action='store_true',help='Record an annotated animation')
    parser.add_argument('--out',help='Recording path (.gif or .mp4)')
    parser.add_argument('--speed',type=float,default=.6,help='Playback rate: 0.6 = slower than real time')
    parser.add_argument('--scene-only',action='store_true')
    parser.add_argument('--stop-on-slip',action='store_true',help='Stop on a persistent innovation-based suspected-slip event (default: log and continue existing endpoint correction)')
    parser.add_argument('--debug',action='store_true',help='Show the full traceback on failure')
    parser.add_argument('--report',help='Write measured execution metrics and phase trace as JSON')
    args=parser.parse_args()
    report=args.report or str(Path.cwd()/'outputs'/'last_run.json')
    try:run(not args.no_gui,args.gif,args.out,args.speed,args.scene_only,report,online=not args.analytic,object_kind=args.object or ("cylinder" if args.analytic else "random"),seed=args.seed,target_xy=args.target_xy,target_yaw=args.target_yaw,stop_on_slip=args.stop_on_slip)
    except KeyboardInterrupt:print('\nViewer closed; stopping.')
    except (RuntimeError,PlanningError) as error:
        if args.debug:raise
        parser.exit(1,f'\n{error}\nDetails saved to {report}\n')

if __name__=='__main__':main()
