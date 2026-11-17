"""Source equivalence, finite geometry, warm start and real PPO/AMP updates."""
from pathlib import Path
from types import SimpleNamespace
import unittest,ast,textwrap,torch
from tensordict import TensorDict
from bootstrap import activate
activate()
from climb.policy import WbcTerrainActorCritic
from climb.ppo import ExtremeZyhPPO
from climb.amp import AMP,AMPConfig,load_pairs
from climb.motion_reference import mirror_transitions
from climb.task_rules import failure_terms,terrain_height,flat_gate,flat_costs,curriculum,crossing_events,foot_edge_mask,body_plane_gate,v1_motion_costs
from climb.core import StairSpec
from climb.settings import ROOT,METHOD
from climb import upstream_rewards
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage


def observations(n=8):
    return TensorDict({'policy':torch.randn(n,531),'critic':torch.randn(n,564)},batch_size=[n])


def pair(obs):
    kwargs={'actor_hidden_dims':[128]*3,'critic_hidden_dims':[128]*3,'activation':'elu'}
    groups={'policy':['policy'],'critic':['critic']}
    source=ActorCritic({'policy':obs['policy'][:,:300],'critic':obs['critic'][:,:333]},groups,12,**kwargs)
    target=WbcTerrainActorCritic(obs,groups,12,**kwargs);target.initialize_from_wbc(source.state_dict())
    return source,target

class Tests(unittest.TestCase):
    def test_source_wbc_initial_actions_values_and_all_parameters_trainable(self):
        obs=observations();source,target=pair(obs)
        for terrain in (0.,.1,.3,1.):
            obs['policy'][:,300:]=terrain;obs['critic'][:,333:]=terrain
            torch.testing.assert_close(target.act_inference(obs),source.actor(obs['policy'][:,:300]),rtol=0,atol=0)
            torch.testing.assert_close(target.evaluate(obs),source.critic(obs['critic'][:,:333]),rtol=0,atol=0)
        self.assertTrue(all(p.requires_grad for p in target.parameters()))

    def test_extreme_reward_functions_are_numerically_identical(self):
        tree=ast.parse((ROOT/'upstream/extreme_legged_robot.py').read_text())
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='LeggedRobot')
        n=9
        view=SimpleNamespace(target_pos_rel=torch.randn(n,2),root_states=torch.randn(n,13),commands=torch.rand(n,3)+.1,
            target_yaw=torch.randn(n),yaw=torch.randn(n),base_lin_vel=torch.randn(n,3),base_ang_vel=torch.randn(n,3),
            env_class=torch.tensor([0,17,17,0,0,17,0,0,0]),projected_gravity=torch.randn(n,3),
            last_dof_vel=torch.randn(n,12),dof_vel=torch.randn(n,12),dt=.02,contact_forces=torch.randn(n,16,3),
            penalised_contact_indices=[1,2,5],feet_indices=[3,6,9,12],last_actions=torch.randn(n,12),actions=torch.randn(n,12),
            torques=torch.randn(n,12),last_torques=torch.randn(n,12),dof_pos=torch.randn(n,12),
            default_dof_pos=torch.randn(n,12),hip_indices=list(range(4)))
        source=(ROOT/'upstream/extreme_legged_robot.py').read_text()
        for name in METHOD['reward_scales']:
            if name=='feet_edge':continue
            name='_reward_'+name;node=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name==name)
            namespace={'torch':torch};exec(textwrap.dedent(ast.get_source_segment(source,node)),namespace)
            torch.testing.assert_close(namespace[name](view),getattr(upstream_rewards,name)(view),rtol=0,atol=0)

    def test_flat_stability_matches_zyh_on_single_plane_and_releases_mixed_steps(self):
        spec=StairSpec();xy=torch.tensor([[[1.,0.],[1.2,0.],[1.4,0.],[1.6,0.]],[[2.1,0.],[2.4,0.],[2.7,0.],[3.,0.]]])
        heights=torch.tensor([.2,.2]);counts=torch.tensor([4,4]);active=torch.ones(2,dtype=torch.bool)
        terrain=terrain_height(xy,heights,counts,spec,active)
        feet=torch.cat((xy,terrain[:,:,None]+.02),-1);force=torch.zeros(2,4,3);force[:,:,2]=10.
        gate=flat_gate(feet,force,terrain);self.assertEqual(gate.tolist(),[1.,0.])
        g=torch.randn(2,3);ang=torch.randn(2,3);vel=torch.randn(2,4,3)
        costs=flat_costs(g,ang,vel,feet,force,terrain,gate,torch.ones(2)*.25)
        source=(ROOT/'upstream/zyh_v1/tasks/direct/climb_skill/mdp/flat_stability.py').read_text()
        tree=ast.parse(source);namespace={'torch':torch,'math':__import__('math'),
            'flat_surface_gate':lambda *a,**k:gate,'box_scan':lambda *a,**k:terrain}
        for name in ('flat_posture_cost','flat_motion_costs'):
            node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
            exec(ast.get_source_segment(source,node),namespace)
        cfg=SimpleNamespace(**METHOD['flat'])
        p,_=namespace['flat_posture_cost'](feet,force,g,heights,cfg)
        angular,slip=namespace['flat_motion_costs'](feet,force,vel,ang,heights,gate,cfg)
        for a,b in [(p,costs['flat_posture']),(angular,costs['flat_angular_velocity']),(slip,costs['flat_loaded_slip'])]:torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_extreme_physical_failure_thresholds(self):
        terms=failure_terms(torch.tensor([.9,1.51,0.,0.]),torch.tensor([.9,0.,1.51,0.]),
            torch.zeros(4,13),torch.zeros(4,18),torch.tensor([.2,.2,.2,-.26]))
        self.assertEqual(torch.stack(list(terms.values())).any(0).tolist(),[False,True,True,True])

    def test_v1_motion_costs_match_pinned_sources_and_body_gate_survives_flight(self):
        n=6;spec=StairSpec()
        root=torch.zeros(n,3);root[:,0]=1.;root[:,1]=torch.linspace(-.1,.1,n)
        yaw=torch.randn(n);h=torch.ones(n)*.2;count=torch.ones(n,dtype=torch.long)*4;active=torch.ones(n,dtype=torch.bool)
        feet=torch.randn(n,4,3);feet[:,:,0]=1.;feet[:,:,1]=0.;feet[:,:,2]=.02
        terrain=terrain_height(feet[:,:,:2],h,count,spec,active)
        forces=torch.randn(n,4,3);forces[:,:,2]=torch.tensor([0.,9.,12.,0.])[None]
        vel=torch.randn(n,4,3);targets=[torch.randn(n,12) for _ in range(3)]
        terms=v1_motion_costs(root,yaw,feet,forces,terrain,vel,*targets)
        ns={'torch':torch,'box_scan':lambda *a,**k:terrain}
        for filename,names in [('gait_quality.py',('target_curvature','contact_slip')),('flat_walking.py',('path_deviation_cost',))]:
            src=(ROOT/'upstream/zyh_v1/tasks/direct/climb_skill/mdp'/filename).read_text();tree=ast.parse(src)
            for name in names:
                node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
                exec(ast.get_source_segment(src,node),ns)
        cfg=SimpleNamespace(**METHOD['flat'])
        expected={'target_curvature':ns['target_curvature'](*targets),
            'contact_slip':ns['contact_slip'](feet,forces,vel,h,cfg),
            'path_deviation':ns['path_deviation_cost'](root),
            'flight':(~(forces[...,2]>2.).any(-1)).float(),'forward_heading_error':1.-yaw.cos()}
        for name in terms:torch.testing.assert_close(terms[name].float(),expected[name],rtol=0,atol=0)
        self.assertEqual(body_plane_gate(root,h,count,spec,active).tolist(),[1.]*n)
        root[0,0]=spec.approach
        self.assertEqual(body_plane_gate(root,h,count,spec,active)[0],0.)

    def test_primary_v1_amp_and_ppo_configuration(self):
        source=__import__('json').loads((ROOT/'upstream/zyh_v1/config.json').read_text())
        for key,value in METHOD['amp'].items():
            if key!='dataset':self.assertEqual(value,source['ppo']['amp'][key])
        for key in ('learning_rate','entropy_coefficient'):
            self.assertEqual(METHOD['ppo'][key],source['ppo'][key])
        self.assertFalse(source['task']['crossing_quality_enabled'])
        self.assertFalse(source['task']['approach_quality_enabled'])
        self.assertFalse(METHOD['ppo']['std_clamp'])
        for name in ('amp.py','motion_reference.py'):
            # AMP only replaces a relative import of the per-leg joint-name tuple.
            current=(ROOT/'climb'/name).read_text()
            reference=(ROOT/'upstream/zyh_v1/learning'/name).read_text()
            if name=='amp.py':
                current=current.replace("LEG_NAMES=tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR') for joint in ('hip','thigh','calf'))",
                    'from ..tasks.direct.climb_skill.task_parameters import LEG_NAMES')
            self.assertEqual(current,reference)

    def test_each_real_riser_and_foot_has_independent_crossing_and_clearance(self):
        spec=StairSpec();before=torch.tensor([[[1.99,0.,.1],[2.29,0.,.5]]]);after=before.clone();after[:,:,0]+=.02
        cross,low=crossing_events(before,after,torch.tensor([.2]),torch.tensor([2]),spec,torch.tensor([True]))
        self.assertEqual(cross[0].tolist(),[[True,False,False,False],[False,True,False,False]])
        self.assertEqual(low[0].tolist(),[[True,False,False,False],[False,False,False,False]])
        self.assertFalse(foot_edge_mask(after,torch.tensor([.2]),torch.tensor([2]),spec,torch.tensor([False])).any())

    def test_zyh_three_success_failure_curriculum(self):
        level=torch.tensor([1,2]);good=torch.tensor([2,0]);bad=torch.tensor([0,2])
        new,g,b=curriculum(level,torch.tensor([True,False]),good,bad,5)
        self.assertEqual(new.tolist(),[2,1]);self.assertEqual(g.tolist(),[0,0]);self.assertEqual(b.tolist(),[0,0])

    def test_amp_dataset_order_mirror_and_no_cross_reset_transitions(self):
        cfg=dict(METHOD['amp']);cfg['dataset']=str(ROOT/cfg['dataset']);amp=AMP(AMPConfig(**cfg),'cpu')
        source=amp.expert[:4];before=source[:,:30];after=source[:,30:]
        shaped,_=amp.transition(before,after,torch.ones(4),torch.ones(4),torch.tensor([False,True,False,True]),.02)
        self.assertEqual(amp.size,2);self.assertEqual(shaped[[1,3]].tolist(),[0.,0.])
        torch.testing.assert_close(mirror_transitions(mirror_transitions(source)),source,rtol=0,atol=0)
        restored=AMP(AMPConfig(**cfg),'cpu');restored.load_state_dict(amp.state_dict())
        self.assertEqual(restored.size,2);torch.testing.assert_close(restored.replay[:2],amp.replay[:2],rtol=0,atol=0)

    def test_real_ppo_updates_original_actor_terrain_and_amp(self):
        torch.manual_seed(12);obs=observations();source,target=pair(obs)
        base={k:v.clone() for k,v in target.actor.base.state_dict().items()}
        algorithm=ExtremeZyhPPO(target,RolloutStorage('rl',8,4,obs,[12],'cpu'),
            learning_rate=METHOD['ppo']['learning_rate'],num_learning_epochs=2,num_mini_batches=2,
            entropy_coef=METHOD['ppo']['entropy_coefficient'],device='cpu')
        discriminator={k:v.clone() for k,v in algorithm.amp.discriminator.state_dict().items()}
        pairs=algorithm.amp.expert[:8]
        extras={'amp_transition':{'before':pairs[:,:30],'after':pairs[:,30:],'before_gate':torch.ones(8),
            'after_gate':torch.ones(8),'movement':torch.ones(8)}}
        with torch.inference_mode():
            for _ in range(4):
                algorithm.act(obs);algorithm.process_env_step(obs,torch.randn(8),torch.zeros(8,dtype=torch.long),extras)
            algorithm.compute_returns(obs)
        self.assertEqual(algorithm.amp.size,32)
        loss=algorithm.update();self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in loss.values()))
        self.assertTrue(any(not torch.equal(v,base[k]) for k,v in target.actor.base.state_dict().items()))
        self.assertTrue(target.actor.height_projection.weight.abs().max()>0)
        self.assertTrue(any(not torch.equal(v,discriminator[k]) for k,v in algorithm.amp.discriminator.state_dict().items()))
        self.assertLessEqual(algorithm.learning_rate,METHOD['ppo']['maximum_learning_rate'])
        self.assertTrue((target.std>0).all())
        _,restored=pair(obs);restored.load_state_dict(target.state_dict())
        torch.testing.assert_close(restored.act_inference(obs),target.act_inference(obs),rtol=0,atol=0)

if __name__=='__main__':unittest.main()
