"""Source equivalence, finite geometry, warm start and real PPO/WBC retention updates."""
from pathlib import Path
from types import SimpleNamespace
import unittest,ast,textwrap,torch
from tensordict import TensorDict
from bootstrap import activate
activate()
from climb.policy import WbcTerrainActorCritic
from climb.ppo import ExtremeZyhPPO
from climb.task_rules import failure_terms,terrain_height,flat_gate,flat_costs,curriculum,crossing_events,foot_edge_mask,body_plane_gate,v1_motion_costs,wbc_flat_mask
from climb.core import StairSpec
from climb.settings import ROOT,METHOD
from climb import upstream_rewards
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage


def observations(n=8):
    return TensorDict({'policy':torch.randn(n,531),'critic':torch.randn(n,564),'wbc_flat_mask':torch.ones(n,1)},batch_size=[n])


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
        self.assertTrue(all(p.requires_grad for k,p in target.named_parameters() if not k.startswith('wbc_teacher.')))
        self.assertTrue(all(not p.requires_grad for p in target.wbc_teacher.parameters()))
        torch.testing.assert_close(target.wbc_teacher(obs['policy'][:,:300]),source.actor(obs['policy'][:,:300]),rtol=0,atol=0)
        inference_obs=obs.exclude('wbc_flat_mask')
        torch.testing.assert_close(target.act_inference(inference_obs),target.act_inference(obs),rtol=0,atol=0)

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



    def test_flat_teacher_labels_release_edges_and_mixed_foot_planes(self):
        spec=StairSpec();root=torch.tensor([[1.,0.,.3],[3.5,0.,.7],[2.,0.,.5],[3.5,0.,.7]])
        feet=root[:,None,:].repeat(1,4,1);feet[:,:,:2]+=torch.tensor([[.2,.15],[.2,-.15],[-.2,.15],[-.2,-.15]])
        feet[3,0,0]=1.9
        mask=wbc_flat_mask(root,feet,torch.ones(4)*.2,torch.ones(4,dtype=torch.long)*2,spec,torch.ones(4,dtype=torch.bool))
        self.assertEqual(mask.tolist(),[1.,1.,0.,0.])
        # The label stays active on flat terrain during flight, with no contact input.
        feet[0,:,2]=1.2
        self.assertEqual(wbc_flat_mask(root,feet,torch.ones(4)*.2,torch.ones(4,dtype=torch.long)*2,spec,torch.ones(4,dtype=torch.bool))[0],1.)

    def test_flat_kl_matches_gaussian_kl_and_has_no_cross_stair_gradient(self):
        obs=observations();source,target=pair(obs)
        torch.testing.assert_close(target.flat_wbc_loss(obs)[0],torch.tensor(0.),rtol=0,atol=0)
        with torch.no_grad():
            target.actor.base[-1].bias.add_(.2)
            target.std.fill_(.15)
        loss,fraction=target.flat_wbc_loss(obs)
        mean=target.act_inference(obs)
        teacher=target.wbc_teacher(obs['policy'][:,:300])
        expected=torch.distributions.kl_divergence(torch.distributions.Normal(teacher,target.wbc_teacher_std),torch.distributions.Normal(mean,target.wbc_teacher_std)).sum(-1).mean()
        torch.testing.assert_close(loss,expected)
        loss.backward()
        self.assertIsNone(target.std.grad)
        self.assertGreater(target.actor.base[-1].bias.grad.abs().max(),0)
        self.assertTrue(all(p.grad is None for p in target.wbc_teacher.parameters()))
        target.zero_grad();obs['wbc_flat_mask'].zero_()
        loss,fraction=target.flat_wbc_loss(obs);loss.backward()
        self.assertEqual(float(loss),0.);self.assertEqual(float(fraction),0.)
        self.assertTrue(all(p.grad is None or p.grad.abs().max()==0 for p in target.parameters()))

    def test_no_amp_or_external_motion_dependency_and_v1_ppo(self):
        import sys,json
        self.assertNotIn('amp',METHOD)
        self.assertNotIn('climb.amp',sys.modules)
        self.assertNotIn('climb.motion_reference',sys.modules)
        self.assertFalse((ROOT/'data/amp_pairs.json').exists())
        original=json.loads((ROOT/'upstream/zyh_v1/config.json').read_text())
        for key in ('learning_rate','entropy_coefficient'):self.assertEqual(METHOD['ppo'][key],original['ppo'][key])

    def _rollout(self,algorithm,obs):
        torch.manual_seed(70)
        with torch.inference_mode():
            for _ in range(4):
                algorithm.act(obs)
                algorithm.process_env_step(obs,torch.randn(8),torch.zeros(8,dtype=torch.long),{})
            algorithm.compute_returns(obs)

    def test_real_ppo_updates_student_and_preserves_original_teacher(self):
        torch.manual_seed(12);obs=observations();source,target=pair(obs)
        before={k:v.clone() for k,v in target.state_dict().items()}
        algorithm=ExtremeZyhPPO(target,RolloutStorage('rl',8,4,obs,[12],'cpu'),num_learning_epochs=2,num_mini_batches=2,learning_rate=.0002,device='cpu')
        self.assertFalse(hasattr(algorithm,'amp'))
        optimized={id(p) for group in algorithm.optimizer.param_groups for p in group['params']}
        self.assertTrue(all(id(p) not in optimized for p in target.wbc_teacher.parameters()))
        self._rollout(algorithm,obs);losses=algorithm.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in losses.values()))
        self.assertEqual(losses['wbc_flat_fraction'],1.)
        self.assertGreater(losses['wbc_flat_kl'],0.)
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in target.state_dict().items() if k.startswith('actor.base.')))
        self.assertGreater(target.actor.height_projection.weight.abs().max(),0)
        for k,v in target.state_dict().items():
            if k.startswith('wbc_teacher'):torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        _,restored=pair(obs);restored.load_state_dict(target.state_dict(),strict=True)
        torch.testing.assert_close(restored.act_inference(obs),target.act_inference(obs),rtol=0,atol=0)
        torch.testing.assert_close(restored.flat_wbc_loss(obs)[0],target.flat_wbc_loss(obs)[0],rtol=0,atol=0)

    def test_zero_flat_mask_is_numerically_original_ppo_update(self):
        import copy
        from rsl_rl.algorithms import PPO
        obs=observations();obs['wbc_flat_mask'].zero_();_,target=pair(obs)
        settings=dict(num_learning_epochs=2,num_mini_batches=2,learning_rate=.0002,device='cpu')
        original=PPO(copy.deepcopy(target),RolloutStorage('rl',8,4,obs,[12],'cpu'),**settings)
        candidate=ExtremeZyhPPO(copy.deepcopy(target),RolloutStorage('rl',8,4,obs,[12],'cpu'),**settings)
        self._rollout(original,obs);self._rollout(candidate,obs)
        torch.manual_seed(80);a=original.update()
        torch.manual_seed(80);b=candidate.update()
        for k,v in a.items():self.assertEqual(v,b[k])
        for k,v in original.policy.state_dict().items():torch.testing.assert_close(v,candidate.policy.state_dict()[k],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
