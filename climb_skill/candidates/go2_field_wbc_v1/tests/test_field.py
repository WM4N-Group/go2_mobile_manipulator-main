"""Behaviour and upstream numerical equivalence, without starting Isaac."""
from pathlib import Path
import unittest,ast,textwrap
from types import SimpleNamespace
import torch
from tensordict import TensorDict
from bootstrap import activate
activate()
from climb.policy import FieldActorCritic
from climb.ppo import FieldPPO
from climb.field_core import field_failure,edge_depth,field_curriculum
from climb import upstream_rewards
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage

ROOT=Path(__file__).resolve().parents[1]

def obs(n=8):
    return TensorDict({'policy':torch.randn(n,531),'critic':torch.randn(n,564)},batch_size=[n])

def pair(o):
    kwargs={'actor_hidden_dims':[128]*3,'critic_hidden_dims':[128]*3,'activation':'elu'}
    groups={'policy':['policy'],'critic':['critic']}
    source=ActorCritic({'policy':o['policy'][:,:300],'critic':o['critic'][:,:333]},groups,12,**kwargs)
    target=FieldActorCritic(o,groups,12,**kwargs);target.initialize_from_wbc(source.state_dict())
    return source,target

class FieldTests(unittest.TestCase):
    def test_warm_start_is_exact_for_all_terrain_and_all_parameters_trainable(self):
        o=obs();source,target=pair(o)
        for height in (0.,.1,.3,1.):
            o['policy'][:,300:]=height;o['critic'][:,333:]=height
            torch.testing.assert_close(target.act_inference(o),source.actor(o['policy'][:,:300]),rtol=0,atol=0)
            torch.testing.assert_close(target.evaluate(o),source.critic(o['critic'][:,:333]),rtol=0,atol=0)
        self.assertTrue(all(p.requires_grad for p in target.parameters()))
        for k,v in source.actor.state_dict().items():
            torch.testing.assert_close(v,target.actor.base.state_dict()[k],rtol=0,atol=0)

    def test_ppo_updates_original_actor_and_terrain_and_reloads(self):
        torch.manual_seed(12);o=obs();source,target=pair(o)
        before={k:v.clone() for k,v in target.actor.base.state_dict().items()}
        terrain=target.actor.height_projection.weight.detach().clone()
        algo=FieldPPO(target,RolloutStorage('rl',8,4,o,[12],'cpu'),
            learning_rate=1.e-4,num_learning_epochs=2,num_mini_batches=2,entropy_coef=0.,device='cpu')
        with torch.no_grad():target.std.fill_(.1)
        self.assertIsInstance(algo.optimizer,torch.optim.AdamW)
        with torch.inference_mode():
            for _ in range(4):
                algo.act(o);algo.process_env_step(o,torch.randn(8),torch.zeros(8,dtype=torch.bool),{})
            algo.compute_returns(o)
        losses=algo.update()
        self.assertTrue((target.std>=.2).all())
        self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in losses.values()))
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in target.actor.base.state_dict().items()))
        self.assertFalse(torch.equal(terrain,target.actor.height_projection.weight))
        _,restored=pair(o);restored.load_state_dict(target.state_dict())
        torch.testing.assert_close(target.act_inference(o),restored.act_inference(o),rtol=0,atol=0)
        for k,v in source.actor.state_dict().items():
            torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_source_pose_thresholds_allow_climbing_tilt(self):
        roll=torch.tensor([.9,1.41,0.,0.]);pitch=torch.tensor([.9,0.,1.61,0.])
        state=torch.zeros(4,13);state[-1,0]=float('nan')
        self.assertEqual(field_failure(roll,pitch,state,torch.zeros(4,18)).tolist(),[False,True,True,True])

    def test_edge_cost_uses_true_finite_edges_and_no_flat_or_phantom_steps(self):
        points=torch.tensor([[[2.,0.,.2],[2.1,0.,.2],[2.3,0.,.4]]]*2)
        risers=torch.tensor([[2.,2.3],[2.,2.3]]);heights=torch.tensor([[.2,.4],[.2,.4]])
        active=torch.tensor([[True,False],[False,False]])
        torch.testing.assert_close(edge_depth(points,risers,heights,active),torch.tensor([[.05,0.,0.],[0.,0.,0.]]))

    def test_curriculum_uses_episode_progress_and_source_penetration_thresholds(self):
        levels=torch.tensor([0,1,2,3,4]);passed=torch.tensor([True,True,False,True,True]);failed=torch.tensor([False,False,True,True,False])
        new,_=field_curriculum(levels,passed,failed,torch.tensor([0.,150.,0.,0.,250.]),torch.ones(5),5)
        self.assertEqual(new.tolist(),[1,1,1,3,3])

    def test_curriculum_normalization_matches_dt_scaled_upstream_episode_sums(self):
        raw=torch.tensor([[80.,70.],[140.,110.]])
        dt=.02;scale=-.05;depth=torch.ones(2)
        source_normalized=(raw*scale*dt).sum(-1)/depth/(scale*dt)
        _,actual=field_curriculum(torch.ones(2,dtype=torch.long),torch.ones(2,dtype=torch.bool),
            torch.zeros(2,dtype=torch.bool),raw.sum(-1),depth,5)
        torch.testing.assert_close(actual,source_normalized)

    def test_reward_functions_match_pinned_source_and_bool_compatibility_fix(self):
        path=ROOT/'upstream/parkour_legged_robot.py';source=path.read_text();tree=ast.parse(source)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LeggedRobot')
        n=7;q=torch.randn(n,12);commands=torch.randn(n,3)
        view=SimpleNamespace(commands=commands,base_lin_vel=torch.randn(n,3),base_ang_vel=torch.randn(n,3),
            root_states=torch.randn(n,13),dof_pos=q,default_dof_pos=torch.randn(n,12),
            torques=torch.randn(n,12),substep_torques=torch.randn(n,4,12),substep_dof_vel=torch.randn(n,4,12),
            substep_exceed_dof_pos_limits=torch.rand(n,4,12)>.5,torque_limits=torch.ones(n,1,12),
            contact_forces=torch.randn(n,16,3),penalised_contact_indices=[1,3,6],dof_error_named_indices=list(range(4)),
            cfg=SimpleNamespace(rewards=SimpleNamespace(tracking_sigma=.25,soft_torque_limit=.9),
                commands=SimpleNamespace(lin_cmd_cutoff=.2,ang_cmd_cutoff=.2)))
        for name in dir(upstream_rewards):
            if not name.startswith('_reward_'):continue
            node=next(v for v in cls.body if isinstance(v,ast.FunctionDef) and v.name==name)
            code=textwrap.dedent(ast.get_source_segment(source,node))
            code=code.replace('torch.abs(self.commands[:, 2] < 0.2)','(self.commands[:, 2] < 0.2)')
            space={'torch':torch};exec(code,space)
            torch.testing.assert_close(getattr(upstream_rewards,name)(view),space[name](view),rtol=0,atol=0)

if __name__=='__main__':unittest.main()
