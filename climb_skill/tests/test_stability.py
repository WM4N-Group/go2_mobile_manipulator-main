import unittest
import torch
from tensordict import TensorDict
from bootstrap import activate
activate()
from climb.core import StabilitySpec, terrain_gate, slew_gate, stable_stance, completion_state
from climb.policy import FrozenWBCActorCritic
from climb.ppo import WBCPreservingPPO
from rsl_rl.modules import ActorCritic
from rsl_rl.storage import RolloutStorage


def observations(n=8):
    context=torch.zeros(n,5);context[:,0]=1.
    return TensorDict({'policy':torch.randn(n,531),'critic':torch.randn(n,564),
        'climb_context':context,'wbc_teacher_weight':torch.ones(n,1)},batch_size=[n])


def policy_pair(obs):
    groups={'policy':['policy'],'critic':['critic']}
    kwargs={'actor_hidden_dims':[128]*3,'critic_hidden_dims':[128]*3,'activation':'elu'}
    source=ActorCritic({'policy':obs['policy'][:,:300],'critic':obs['critic'][:,:333]},groups,12,**kwargs)
    policy=FrozenWBCActorCritic(obs,groups,12,**kwargs)
    policy.initialize_from_wbc(source.state_dict())
    return source,policy


class StabilityTests(unittest.TestCase):
    def test_gate_suppresses_flat_and_slews_without_touching_other_envs(self):
        s=StabilitySpec().validate()
        scan=torch.zeros(2,231);scan[1,0]=.3
        torch.testing.assert_close(terrain_gate(scan,s),torch.tensor([0.,1.]))
        gate=slew_gate(torch.tensor([0.,.5]),torch.tensor([1.,0.]),.02,s)
        torch.testing.assert_close(gate,torch.tensor([.02,.48]))
        for _ in range(200):gate=slew_gate(gate,torch.tensor([1.,0.]),.02,s)
        torch.testing.assert_close(gate,torch.tensor([1.,0.]))
        for bad in [StabilitySpec(gate_rate=-1),StabilitySpec(flat_residual_limit=3.),
                    StabilitySpec(roll_limit=float('nan'))]:
            with self.assertRaises(ValueError):bad.validate()

    def test_each_new_stability_condition_can_prevent_completion(self):
        s=StabilitySpec()
        args=[torch.ones(10,dtype=torch.bool)]+[torch.zeros(10) for _ in range(8)]
        for col,bad in enumerate([.11,.13,.04,.09,.21,.06,.26,.03],start=1):
            args[col][col]=bad
        args[0][9]=False
        result=stable_stance(*args[:1],*args[1:9],s)
        self.assertEqual(result.tolist(),[True]+[False]*9)

    def test_three_second_dwell_then_five_second_hold_never_hides_a_loss(self):
        count=torch.zeros(2,dtype=torch.long)
        completed=torch.zeros(2,dtype=torch.bool)
        at=torch.full((2,),-1,dtype=torch.long)
        failed=completed.clone()
        for step in range(400):
            stable=torch.ones(2,dtype=torch.bool)
            if step==200:stable[1]=False
            count,completed,at,failed,success=completion_state(count,completed,at,failed,
                stable,torch.zeros(2,dtype=torch.bool),torch.full((2,),step),.02,3.,5.)
            if step==148:self.assertFalse(completed.any())
            if step==149:
                self.assertTrue(completed.all());self.assertFalse(success.any())
                self.assertEqual(at.tolist(),[149,149])
            if step<399:self.assertFalse(success.any())
        self.assertEqual(success.tolist(),[True,False])
        self.assertEqual(failed.tolist(),[False,True])

    def test_dwell_resets_on_interruption_before_completion(self):
        count=torch.zeros(1,dtype=torch.long);completed=torch.zeros(1,dtype=torch.bool)
        at=torch.full((1,),-1,dtype=torch.long);failed=completed.clone()
        for step in range(200):
            stable=torch.tensor([step!=100])
            count,completed,at,failed,_=completion_state(count,completed,at,failed,stable,
                torch.zeros(1,dtype=torch.bool),torch.tensor([step]),.02,3.,0.)
        self.assertFalse(completed.any());self.assertEqual(count.item(),99)

    def test_wbc_initial_actions_and_critic_values_preserved(self):
        obs=observations();source,policy=policy_pair(obs)
        base={'policy':obs['policy'][:,:300],'critic':obs['critic'][:,:333]}
        torch.testing.assert_close(policy.act_inference(obs),source.act_inference(base),rtol=0,atol=0)
        torch.testing.assert_close(policy.evaluate(obs),source.evaluate(base),rtol=0,atol=0)
        self.assertTrue(all(not p.requires_grad for p in policy.actor.base.parameters()))
        self.assertTrue(all(p.requires_grad for p in policy.critic.base.parameters()))
        self.assertEqual(policy.get_actor_obs(obs).shape,(8,536))
        self.assertEqual(policy.get_critic_obs(obs).shape,(8,569))

    def test_residual_bounds_and_teacher_loss_mask(self):
        obs=observations();_,policy=policy_pair(obs)
        with torch.no_grad():policy.actor.correction[-1].bias.fill_(100.)
        teacher=policy.actor.base(obs['policy'][:,:300])
        flat=policy.act_inference(obs)-teacher
        self.assertLessEqual(flat.abs().max().item(),.100001)
        obs['climb_context'][:,4]=1.
        stairs=policy.act_inference(obs)-teacher
        self.assertLessEqual(stairs.abs().max().item(),2.000001)
        self.assertGreater(stairs.abs().min().item(),1.99)
        self.assertGreater(policy.teacher_loss(obs,policy.act_inference(obs)).item(),0.)
        obs['wbc_teacher_weight'].zero_()
        self.assertEqual(policy.teacher_loss(obs,policy.act_inference(obs)).item(),0.)

    def test_actual_ppo_update_preserves_teacher_and_trains_residual(self):
        torch.manual_seed(9)
        obs=observations();_,policy=policy_pair(obs)
        with torch.no_grad():policy.actor.correction[-1].bias.fill_(.4)
        before={k:v.clone() for k,v in policy.actor.base.state_dict().items()}
        residual=policy.actor.correction[-1].weight.detach().clone()
        storage=RolloutStorage('rl',8,4,obs,[12],'cpu')
        algo=WBCPreservingPPO(policy,storage,num_learning_epochs=2,num_mini_batches=2,
            learning_rate=1.e-4,desired_kl=.01,schedule='adaptive',device='cpu')
        frozen_ids={id(p) for p in policy.actor.base.parameters()}
        self.assertFalse(any(id(p) in frozen_ids for g in algo.optimizer.param_groups for p in g['params']))
        with torch.inference_mode():
            for _ in range(4):
                algo.act(obs)
                algo.process_env_step(obs,torch.randn(8),torch.zeros(8,dtype=torch.bool),{})
            algo.compute_returns(obs)
        losses=algo.update()
        self.assertLessEqual(algo.learning_rate,3.e-4)
        self.assertGreater(losses['wbc_teacher'],0.)
        self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in losses.values()))
        for k,v in policy.actor.base.state_dict().items():
            torch.testing.assert_close(v,before[k],rtol=0,atol=0)
        self.assertGreater((policy.actor.correction[-1].weight-residual).abs().max().item(),0.)
        _,restored=policy_pair(obs)
        restored.load_state_dict(policy.state_dict())
        torch.testing.assert_close(restored.act_inference(obs),policy.act_inference(obs),rtol=0,atol=0)

    def test_adaptive_lr_stays_capped_when_actor_kl_is_small(self):
        obs=observations();_,policy=policy_pair(obs)
        algo=WBCPreservingPPO(policy,RolloutStorage('rl',8,4,obs,[12],'cpu'),
            num_learning_epochs=5,num_mini_batches=4,learning_rate=1.e-4,
            desired_kl=10.,schedule='adaptive',max_learning_rate=2.e-4,device='cpu')
        with torch.inference_mode():
            for _ in range(4):
                algo.act(obs)
                algo.process_env_step(obs,torch.randn(8),torch.zeros(8,dtype=torch.bool),{})
            algo.compute_returns(obs)
        algo.update()
        self.assertLessEqual(algo.learning_rate,2.e-4)
        self.assertTrue(all(g['lr']<=2.e-4 for g in algo.optimizer.param_groups))


if __name__=='__main__':unittest.main()
