"""Physical/contract regressions independent of Isaac Sim, ROS and robot hardware."""
import hashlib
import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'deploy'),str(ROOT/'scripts')]
import policy_contract as spec
from motion import Motion,trajectory_duration,quintic
from standard_runtime import StandardPolicy,observation
from validate_export import validate
from mujoco_state import refresh_base_state


ENV_SOURCE=ROOT/'source/locomanipulation_teleop_isaaclab/locomanipulation_teleop_isaaclab/tasks/locomanipulation/locomanipulation_env.py'


def environment_method(name, **scope):
    method=next(node for node in ast.walk(ast.parse(ENV_SOURCE.read_text()))
                if isinstance(node,ast.FunctionDef) and node.name==name)
    scope={'torch':torch,'spec':spec,**scope}
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(ENV_SOURCE),'exec'),scope)
    return scope[name]


class MotionTests(unittest.TestCase):
    def test_trajectory_speed_acceleration_and_endpoint_continuity(self):
        delta=torch.tensor([[2.8,-2.5,.1,1.,-.7,2.]])
        duration=trajectory_duration(delta).item()
        t=torch.linspace(0,1,20001,dtype=torch.float64)
        q=quintic(t)[:,None]*delta.double()
        velocity=torch.diff(q,dim=0)/(duration/(len(t)-1))
        acceleration=torch.diff(velocity,dim=0)/(duration/(len(t)-1))
        self.assertLessEqual(velocity.abs().max(),spec.ARM_SPEED+1e-5)
        self.assertLessEqual(acceleration.abs().max(),spec.ARM_ACCEL+1e-5)
        self.assertLess(velocity[[0,-1]].abs().max(),1e-6)
        np.testing.assert_allclose(q[-1].numpy(),delta.numpy()[0])

    def test_never_retarget_before_actual_arrival_and_stall_fault(self):
        m=Motion(1,'cpu');ids=torch.tensor([0]);m.reset(ids,False)
        m.advance(m.arm.clone(),.02,random_commands=False)
        chosen=m.target.clone()
        actual=m.start.clone()
        for _ in range(math.ceil((m.duration.item()+3.1)/.02)):
            m.advance(actual,.02,random_commands=False)
            torch.testing.assert_close(m.target,chosen)
        self.assertTrue(m.fault.item())

    def test_partial_reset_does_not_modify_other_environments(self):
        m=Motion(4,'cpu');m.reset(torch.arange(4),False)
        m.advance(m.arm.clone(),.02)
        before={key:getattr(m,key)[1:].clone() for key in ('arm','elapsed','target','commands','command_time')}
        m.reset(torch.tensor([0]),False)
        for key,value in before.items():torch.testing.assert_close(getattr(m,key)[1:],value)
        self.assertTrue(torch.all(m.commands[0]==0))

    def test_command_ramps_and_hold_arm_mode(self):
        m=Motion(1,'cpu');m.reset(torch.tensor([0]),False)
        initial=m.arm.clone();m.set_commands(torch.tensor([spec.COMMAND_HIGH]))
        m.advance(initial,.02,random_commands=False,update_arm=False)
        self.assertTrue(torch.all(m.commands.abs()<=m.rate*.02+1e-7))
        torch.testing.assert_close(m.arm,initial)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=mujoco.MjModel.from_xml_path(str(spec.MODEL.parent/'scene_standard_flat.xml'))

    def test_model_has_standard_arm_and_only_18_active_joints(self):
        m=self.model
        self.assertEqual(m.nv,24)
        self.assertEqual(m.nu,18)
        self.assertAlmostEqual(m.body('piper_base').mass[0],1.02)
        np.testing.assert_allclose(m.body('link3').pos,[.28503,0,0])
        np.testing.assert_allclose(m.joint('joint6').range,[-math.radians(120),math.radians(120)])
        self.assertTrue(np.all(m.body_inertia[1:]>0))

    def test_standard_urdf_forward_kinematics_matches_mujoco(self):
        urdf=ET.parse(ROOT.parents[1]/'models/piper/piper.urdf').getroot()
        data=mujoco.MjData(self.model)
        data.qpos[:]=0
        q=np.array([.3,1.2,-1.8,.4,-.2,.8])
        data.qpos[3]=1
        for name,v in zip(spec.ARMS,q):data.qpos[self.model.joint(name).qposadr]=v
        mujoco.mj_forward(self.model,data)
        x=np.eye(4);x[2,3]=.07
        for name,v in zip(spec.ARMS,q):
            joint=urdf.find(f"joint[@name='{name}']");origin=joint.find('origin')
            r,p,y=map(float,origin.get('rpy').split())
            rx=np.array([[1,0,0],[0,np.cos(r),-np.sin(r)],[0,np.sin(r),np.cos(r)]])
            ry=np.array([[np.cos(p),0,np.sin(p)],[0,1,0],[-np.sin(p),0,np.cos(p)]])
            rz=np.array([[np.cos(y),-np.sin(y),0],[np.sin(y),np.cos(y),0],[0,0,1]])
            t=np.eye(4);t[:3,:3]=rz@ry@rx;t[:3,3]=list(map(float,origin.get('xyz').split()))
            turn=np.eye(4);turn[:2,:2]=[[np.cos(v),-np.sin(v)],[np.sin(v),np.cos(v)]]
            x=x@t@turn
        np.testing.assert_allclose(data.xpos[self.model.body('link6').id],x[:3,3],atol=1e-7)
        np.testing.assert_allclose(data.xmat[self.model.body('link6').id].reshape(3,3),x[:3,:3],atol=1e-7)

    def test_motion_graph_is_connected_and_all_paths_clear(self):
        bank=json.loads((ROOT/'config/arm_motion_library.json').read_text())
        self.assertEqual(bank['model_sha256'],hashlib.sha256(spec.MODEL.read_bytes()).hexdigest())
        visited={0};todo=[0]
        while todo:
            for n in bank['edges'][todo.pop()]:
                if n not in visited:visited.add(n);todo.append(n)
        self.assertEqual(len(visited),len(bank['poses']))
        m=self.model;d=mujoco.MjData(m)
        arm_ids={m.body(n).id for n in ('piper_base','gripper_base',*(f'link{i}' for i in range(1,9)))}
        for i,targets in enumerate(bank['edges']):
            for j in targets:
                if j<i:continue
                for t in np.linspace(0,1,bank['path_samples']):
                    d.qpos[:]=0;d.qpos[2]=.22;d.qpos[3]=1
                    for n,v in zip(spec.LEGS,spec.HOME_LEGS):d.qpos[m.joint(n).qposadr]=v
                    for n,a,b in zip(spec.ARMS,bank['poses'][i],bank['poses'][j]):d.qpos[m.joint(n).qposadr]=a*(1-t)+b*t
                    mujoco.mj_forward(m,d)
                    for c in d.contact:
                        bodies={int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])}
                        self.assertFalse(c.dist<0 and bodies & arm_ids,(i,j,t,bodies))


class ArmObservationTests(unittest.TestCase):
    def test_training_and_deployment_use_actual_arm_angles_with_zero_origin(self):
        # Execute the real training method without importing Isaac or taking GPU resources.
        source=ROOT/'source/locomanipulation_teleop_isaaclab/locomanipulation_teleop_isaaclab/tasks/locomanipulation/locomanipulation_env.py'
        tree=ast.parse(source.read_text())
        method=next(node for node in ast.walk(tree)
                    if isinstance(node,ast.FunctionDef) and node.name=='_get_observations')
        scope={'torch':torch,'spec':spec,
               'legacy':SimpleNamespace(_get_privileged_observation=lambda _:torch.zeros(1,33))}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),scope)
        get_observations=scope['_get_observations']
        actual_arm=torch.tensor([[.2,.8,-.7,-.3,.1,.4]])
        data=SimpleNamespace(root_lin_vel_b=torch.tensor([[.1,.2,.3]]),
            root_ang_vel_b=torch.tensor([[.4,.5,.6]]),projected_gravity_b=torch.tensor([[0.,0.,-1.]]),
            joint_pos=torch.cat((torch.tensor([spec.HOME_LEGS])+.1,actual_arm),dim=-1),
            joint_vel=torch.arange(18,dtype=torch.float32).reshape(1,18)*.01)
        motion=Motion(1,'cpu')
        motion.commands[:]=torch.tensor([[.2,0.,0.,.1,-.02]])
        motion.command_target[:]=motion.commands
        raw=SimpleNamespace(motion=motion,
            phase=torch.tensor([[0.,.5,.5,0.]]),_robot=SimpleNamespace(data=data),
            leg_ids=list(range(12)),arm_ids=list(range(12,18)),
            default_leg=torch.tensor(spec.HOME_LEGS),
            arm_observation_reference=torch.tensor(spec.ARM_OBSERVATION_REFERENCE),
            actions=torch.arange(12,dtype=torch.float32).reshape(1,12)*.02,
            history=torch.zeros(1,5,60),history_version=torch.tensor([-1]),
            common_step_counter=0,num_envs=1,_legacy_view=lambda:None,
            episode_length_buf=torch.zeros(1,dtype=torch.long),max_episode_length=1000,
            step_dt=.02,cfg=SimpleNamespace(random_commands=False))
        for arm in (actual_arm,torch.zeros_like(actual_arm)):
            data.joint_pos[:,12:]=arm
            result=get_observations(raw)
            deployment=observation(data.root_lin_vel_b[0],data.root_ang_vel_b[0],
                data.projected_gravity_b[0],raw.motion.commands[0],data.joint_pos[0,:12],
                data.joint_vel[0,:12],raw.actions[0],raw.phase[0],arm[0])
            np.testing.assert_allclose(result['policy'][0,-60:].numpy(),deployment,atol=1e-7)
            torch.testing.assert_close(result['policy'][0,-6:],arm[0])
            torch.testing.assert_close(result['critic'][0,294:300],arm[0])
            self.assertEqual(tuple(result['policy'].shape),(1,300))
            self.assertEqual(tuple(result['critic'].shape),(1,333))
            raw.common_step_counter+=1

    def test_contract_rejects_previous_or_wrong_arm_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path=spec.write_manifest(directory)
            current=json.loads(path.read_text())
            self.assertEqual(current['arm_observation_reference'],[0.]*6)
            for field,value in (('schema','go2-standard-piper-legacy7999-restored-v2'),
                                ('arm_observation_reference',list(spec.HOME_ARM))):
                stale=dict(current);stale[field]=value
                path.write_text(json.dumps(stale))
                with self.assertRaises(ValueError):spec.validate_manifest(path)


class ExportTests(unittest.TestCase):
    def test_exported_actor_parity_history_and_schema_rejection(self):
        torch.manual_seed(42)
        actor=torch.nn.Sequential(torch.nn.Linear(300,32),torch.nn.ELU(),torch.nn.Linear(32,12)).eval()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);spec.write_manifest(path)
            torch.jit.trace(actor,torch.zeros(1,300)).save(str(path/'policy.pt'))
            torch.onnx.export(actor,torch.zeros(1,300),str(path/'policy.onnx'),
                input_names=['obs'],output_names=['actions'],opset_version=17,dynamo=False)
            result=validate(path,8);self.assertTrue(result['passed'])
            runner=StandardPolicy(path)
            runner.infer(np.ones(60));runner.infer(np.full(60,2))
            np.testing.assert_array_equal(runner.history[-2:],np.array([[1]*60,[2]*60]))
            manifest=json.loads((path/'policy_contract.json').read_text());manifest['schema']='legacy'
            (path/'policy_contract.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):StandardPolicy(path)


class TimingTests(unittest.TestCase):
    def test_legacy_schedule_boundaries_stationary_subset_and_height(self):
        torch.manual_seed(9)
        motion=Motion(512,'cpu');ids=torch.arange(512)
        motion.reset(ids,False)
        steps=torch.zeros(512,dtype=torch.long)
        motion.prepare_commands(steps,1000,ids,.02,True)
        torch.testing.assert_close(motion.commands[:500,:3],torch.zeros(500,3))
        self.assertTrue(torch.any(motion.commands[500:,:3]!=0))
        initial=motion.commands.clone()
        motion.prepare_commands(steps+699,1000,ids,.02,True)
        torch.testing.assert_close(motion.commands[:,:4],initial[:,:4])
        motion.prepare_commands(steps+700,1000,ids,.02,True)
        self.assertFalse(torch.equal(motion.commands[500:,:3],initial[500:,:3]))
        motion.prepare_commands(steps+850,1000,ids,.02,True)
        torch.testing.assert_close(motion.commands[:,:3],torch.zeros(512,3))
        motion.prepare_commands(steps+900,1000,ids,.02,True)
        self.assertTrue(torch.any(motion.commands[:,3]!=0))
        self.assertTrue(torch.all(motion.commands[:,3].abs()<=.3))
        self.assertTrue(torch.all(motion.commands[:,4] >= spec.COMMAND_LOW[4]))
        self.assertTrue(torch.all(motion.commands[:,4] <= spec.COMMAND_HIGH[4]))

    def test_height_v2_schedule_extended_range_slew_and_partial_reset(self):
        torch.manual_seed(42)
        motion=Motion(512,'cpu');ids=torch.arange(512)
        motion.reset(ids,False)
        steps=torch.zeros(512,dtype=torch.long)
        motion.prepare_commands(steps,1000,ids,.02,True)
        targets=motion.command_target[:,4].clone()
        self.assertLess(targets.min(),-.075)
        self.assertGreater(targets.max(),.045)
        self.assertTrue(torch.all((motion.command_time>=3)&(motion.command_time<=6)))
        self.assertLessEqual(motion.commands[:,4].abs().max(),.0008001)
        for i in range(1,100):
            previous=motion.commands[:,4].clone()
            motion.prepare_commands(steps+i,1000,ids,.02,True)
            torch.testing.assert_close(motion.command_target[:,4],targets)
            self.assertLessEqual((motion.commands[:,4]-previous).abs().max(),.0008001)
        before=motion.command_target[:,4].clone()
        motion.command_time[0]=.01
        motion.prepare_commands(steps+100,1000,torch.tensor([0]),.02,True)
        self.assertNotEqual(motion.command_target[0,4],before[0])
        torch.testing.assert_close(motion.command_target[1:,4],before[1:])
        others={key:getattr(motion,key)[1:].clone() for key in ('commands','command_target','command_time')}
        motion.reset(torch.tensor([0]),False)
        for key,value in others.items():torch.testing.assert_close(getattr(motion,key)[1:],value)
        # Turning sampling off preserves the original v4 zero-height behavior.
        schedule=spec.LEGACY_COMMAND_SCHEDULE
        enabled=schedule['random_height'];schedule['random_height']=False
        try:
            motion.reset(ids,False)
            motion.prepare_commands(steps,1000,ids,.02,True)
            torch.testing.assert_close(motion.commands[:,4],torch.zeros(512))
        finally:
            schedule['random_height']=enabled

    def test_action_reward_and_observation_share_commands_and_phase(self):
        # At the 14s resampling boundary, the action and ALL reward terms must
        # still refer to the inputs seen in the previous observation.
        motion=Motion(1,'cpu');motion.reset(torch.tensor([0]),False)
        raw=SimpleNamespace(motion=motion,cfg=SimpleNamespace(random_commands=True,arm_motion=True,arm_tracking_limit=.12),
            _robot=SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.zeros(1,3),root_ang_vel_b=torch.zeros(1,3),
                projected_gravity_b=torch.tensor([[0.,0.,-1.]]),joint_pos=torch.tensor([spec.HOME_LEGS+spec.HOME_ARM]),
                joint_vel=torch.zeros(1,18))),leg_ids=list(range(12)),arm_ids=list(range(12,18)),
            default_leg=torch.tensor(spec.HOME_LEGS),arm_observation_reference=torch.tensor(spec.ARM_OBSERVATION_REFERENCE),
            phase=torch.tensor([[0.,.5,.5,0.]]),history=torch.zeros(1,5,60),history_version=torch.tensor([-1]),
            episode_length_buf=torch.tensor([699]),max_episode_length=1000,step_dt=.02,common_step_counter=0,num_envs=1,
            actions=torch.zeros(1,12),previous_actions=torch.zeros(1,12),older_actions=torch.zeros(1,12),
            leg_target=torch.zeros(1,12),velocity_distance=torch.zeros(1),arm_error_time=torch.zeros(1),episode_metrics={},device='cpu')
        raw._legacy_view=lambda:SimpleNamespace(_velocity_commands=motion.commands[:,:3],
            _pose_commands=motion.commands[:,3:],_phase_signal=raw.phase)
        observe=environment_method('_get_observations',legacy=SimpleNamespace(_get_privileged_observation=lambda _:torch.zeros(1,33)))
        observed=observe(raw)['policy'].clone()
        commands=motion.commands.clone();phase=raw.phase.clone()
        environment_method('_pre_physics_step')(raw,torch.zeros(1,12))
        terms=[]
        class RewardProbe:
            def __getattr__(self,name):
                def evaluate(view):
                    torch.testing.assert_close(view._velocity_commands,commands[:,:3])
                    torch.testing.assert_close(view._pose_commands,commands[:,3:])
                    torch.testing.assert_close(view._phase_signal,phase)
                    terms.append(name)
                    return torch.zeros(1)
                return evaluate
        environment_method('_get_rewards',legacy=RewardProbe(),LEGACY=json.loads((ROOT/'config/legacy7999_training.json').read_text()))(raw)
        self.assertEqual(len(terms),17)
        torch.testing.assert_close(observed[0,-51:-46],commands[0])
        raw.episode_length_buf+=1;raw.common_step_counter+=1
        next_obs=observe(raw)['policy'].clone()
        self.assertFalse(torch.equal(commands,motion.commands))
        torch.testing.assert_close(raw.phase,(phase+1.4*.02)%1.)
        torch.testing.assert_close(observe(raw)['policy'],next_obs)
        torch.testing.assert_close(raw.phase,(phase+1.4*.02)%1.)

    def test_external_slew_waits_until_next_observation(self):
        motion=Motion(1,'cpu');ids=torch.tensor([0]);motion.reset(ids,False)
        motion.set_commands(torch.tensor([spec.COMMAND_HIGH]))
        motion.advance(motion.arm.clone(),.02,update_commands=False)
        torch.testing.assert_close(motion.commands,torch.zeros(1,5))
        motion.prepare_commands(torch.tensor([1]),1000,ids,.02,False)
        torch.testing.assert_close(motion.commands,torch.tensor([[.01,.01,.016,.006,.0008]]))


class MujocoStateTests(unittest.TestCase):
    def test_com_velocity_matches_rigid_body_transport_and_finite_difference(self):
        model=mujoco.MjModel.from_xml_path(str(spec.MODEL.parent/'scene_standard_flat.xml'))
        data=mujoco.MjData(model);base=model.body('base').id
        data.qpos[2]=2.;data.qpos[3:7]=[math.cos(.3),0.,math.sin(.3),0.]
        data.qvel[:6]=[.2,.1,-.05,.3,.8,-.5]
        rotation,linear,angular,position=refresh_base_state(model,data,base)
        expected=data.qvel[:3]+np.cross(rotation@data.qvel[3:6],rotation@model.body_ipos[base])
        np.testing.assert_allclose(rotation@linear,expected,atol=1e-12)
        self.assertGreater(np.linalg.norm(linear-rotation.T@data.qvel[:3]),.001)
        com=data.xipos[base].copy()
        mujoco.mj_integratePos(model,data.qpos,data.qvel,1e-7)
        mujoco.mj_forward(model,data)
        np.testing.assert_allclose((data.xipos[base]-com)/1e-7,expected,atol=1e-7)

    def test_state_is_refreshed_after_integration(self):
        model=mujoco.MjModel.from_xml_path(str(spec.MODEL.parent/'scene_standard_flat.xml'))
        data=mujoco.MjData(model);base=model.body('base').id
        data.qpos[2]=2.;data.qvel[:6]=[.2,0.,0.,0.,1.,.5]
        mujoco.mj_forward(model,data);mujoco.mj_step(model,data)
        stale=data.xmat[base].copy()
        rotation,linear,angular,position=refresh_base_state(model,data,base)
        expected=np.empty(9);mujoco.mju_quat2Mat(expected,data.qpos[3:7])
        np.testing.assert_allclose(rotation,expected.reshape(3,3),atol=1e-12)
        np.testing.assert_allclose(position,data.qpos[:3],atol=1e-12)
        self.assertGreater(np.max(np.abs(stale-expected)),1e-5)


if __name__=='__main__':unittest.main()
