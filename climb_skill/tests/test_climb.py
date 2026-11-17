import copy
import json
import tempfile
import unittest
from pathlib import Path
import torch
from bootstrap import activate,ROOT
activate()
from climb.core import StairSpec,stair_boxes,completion_candidate,update_hold,stage_index,route_progress,curriculum_update,relative_height_scan,goal_velocity_reward,support_edge_penalty
from climb.contract import manifest,validate_wbc_checkpoint,verify_reference

class GeometryTests(unittest.TestCase):
    def test_exact_stage_heights_and_continuous_stair_geometry(self):
        spec=StairSpec(steps=4)
        self.assertEqual([stage_index(x,4) for x in (.01,.26,.51,.76,.99)],[0,1,2,3,3])
        for height in spec.heights:
            boxes=stair_boxes(spec,height)
            for i,(extent,center) in enumerate(boxes[1:]):
                self.assertAlmostEqual(center[2]+extent[2]/2,(i+1)*height)
                self.assertAlmostEqual(center[0]-extent[0]/2,spec.spawn_x+spec.approach+i*spec.tread_depth)
                if i+1<spec.steps:
                    self.assertAlmostEqual(center[0]+extent[0]/2,boxes[i+2][1][0]-boxes[i+2][0][0]/2)
    def test_invalid_and_oversized_stairs_rejected(self):
        for spec in [StairSpec(heights=(.2,.1)),StairSpec(heights=(.31,)),StairSpec(steps=12,tread_depth=1)]:
            with self.assertRaises(ValueError):spec.validate()

class CompletionTests(unittest.TestCase):
    def fixture(self):
        spec=StairSpec(steps=1,steps_by_stage=(1,1,1,1,1))
        root=torch.tensor([[spec.goal_x,0,.52]])
        feet=torch.tensor([[[2.3,.2,.2],[2.3,-.2,.2],[2.1,.2,.2],[2.1,-.2,.2]]])
        return spec,root,feet,torch.ones((1,4),dtype=torch.bool),torch.tensor([.2])
    def test_front_feet_only_and_airborne_do_not_succeed(self):
        s,r,f,c,h=self.fixture()
        self.assertTrue(completion_candidate(r,f,c,h,s).item())
        f[0,2:,0]=1.9
        self.assertFalse(completion_candidate(r,f,c,h,s).item())
        f[0,2:,0]=2.1;c[0,2]=False
        self.assertFalse(completion_candidate(r,f,c,h,s).item())
    def test_stillness_must_be_continuous_and_local(self):
        hold=torch.zeros(2)
        for _ in range(50):hold=update_hold(hold,torch.tensor([True,False]),torch.zeros(2),.02)
        self.assertAlmostEqual(float(hold[0]),1.,places=5)
        self.assertEqual(float(hold[1]),0.)
        hold=update_hold(hold,torch.tensor([True,True]),torch.tensor([.2,0.]),.02)
        self.assertEqual(float(hold[0]),0.)
        self.assertAlmostEqual(float(hold[1]),.02,places=6)
    def test_progress_is_signed_and_bounded(self):
        a=torch.tensor([0.]);b=torch.tensor([.005])
        self.assertAlmostEqual(float(route_progress(a,b,.02)+route_progress(b,a,.02)),0.)
        self.assertLessEqual(float(route_progress(a,torch.tensor([100.]),.02)),.010001)

class ContractTests(unittest.TestCase):
    def test_reference_and_selected_arm_observation_origin_preserved(self):
        import policy_contract as wbc
        self.assertGreater(verify_reference(),0)
        m=manifest(StairSpec().to_dict())
        self.assertEqual(m['arm_target'],[0]*6)
        self.assertEqual(m['wbc_contract']['default_arm_position'],[0,1,-1.2,0,.2,0])
        self.assertEqual(m['wbc_contract']['schema'],'go2-standard-piper-legacy7999-timing-com-height-v5')
        self.assertEqual(m['wbc_contract']['arm_observation_reference'],[0]*6)
        self.assertEqual((len(wbc.HOME_ARM),m['actor_input'],m['critic_input']),(6,531,564))
    def test_same_size_but_different_observation_contract_rejected(self):
        expected=json.loads((ROOT/'WBC_EXPECTED_CONTRACT.json').read_text())
        with tempfile.TemporaryDirectory() as td:
            run=Path(td);(run/'params').mkdir();ckpt=run/'model.pt';ckpt.write_bytes(b'not_loaded')
            changed=copy.deepcopy(expected);changed['schema']='go2-standard-piper-legacy7999-zero-arm-observation-v3'
            (run/'params/policy_contract.json').write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'contract mismatch'):validate_wbc_checkpoint(ckpt)



class ParkourTests(unittest.TestCase):
    def test_stair_count_and_height_progress_together(self):
        spec=StairSpec().validate()
        self.assertEqual(list(spec.heights),[.1,.15,.2,.25,.3])
        for height,count in zip(spec.heights,spec.steps_by_stage):
            boxes=stair_boxes(spec,height,count)
            self.assertEqual(len(boxes),count+1)
            self.assertAlmostEqual(boxes[-1][1][2]+boxes[-1][0][2]/2,height*count)

    def test_outcome_curriculum_promote_demote_clamp_and_incomplete(self):
        spec=StairSpec()
        level=torch.tensor([0,2,2,4,0,2])
        episodes=torch.tensor([32,32,32,32,32,31])
        successes=torch.tensor([26,9,20,32,0,31])
        new,ep,ok=curriculum_update(level,episodes,successes,spec)
        self.assertEqual(new.tolist(),[1,1,2,4,0,2])
        self.assertEqual(ep.tolist(),[0,0,0,0,0,31])
        self.assertEqual(ok.tolist(),[0,0,0,0,0,31])

    def test_height_scan_translation_invariance_and_invalid_rays(self):
        root=torch.tensor([.35]);hits=torch.tensor([[0.,.2,float('inf'),float('nan')]])
        scan=relative_height_scan(root,hits,.35)
        torch.testing.assert_close(scan,torch.tensor([[0.,-.2,1.,1.]]))
        torch.testing.assert_close(relative_height_scan(root+10,hits+10,.35),scan)

    def test_goal_velocity_rejects_sideways_backwards_and_excess_speed(self):
        velocity=torch.tensor([[.25,0.],[0.,.25],[-.25,0.],[1.,0.]])
        goal=torch.tensor([[1.,0.]]).repeat(4,1)
        torch.testing.assert_close(goal_velocity_reward(velocity,goal,torch.full((4,),.25)),torch.tensor([1.,0.,-1.,1.]))
        stopped=goal_velocity_reward(velocity,goal,torch.zeros(4))
        self.assertTrue((stopped<1.).all())

    def test_edge_penalty_requires_support_and_active_riser(self):
        spec=StairSpec()
        feet=torch.tensor([[[2.01,0.,.2],[2.01,0.,.5],[2.31,0.,.2],[2.01,0.,.2]]])
        contact=torch.tensor([[True,False,True,False]])
        # Only the first foot is supporting near an active edge of a one-step stair.
        penalty=support_edge_penalty(feet,contact,torch.tensor([.2]),torch.tensor([1]),torch.tensor([True]),spec)
        self.assertEqual(penalty.item(),1.)

    def test_transfer_preserves_wbc_actions_values_and_learns_terrain(self):
        from rsl_rl.modules import ActorCritic
        from climb.policy import ParkourActorCritic
        groups={'policy':['policy'],'critic':['critic']}
        base_obs={'policy':torch.randn(8,300),'critic':torch.randn(8,333)}
        obs={key:torch.cat((value,torch.randn(8,231)),dim=-1) for key,value in base_obs.items()}
        kwargs={'actor_hidden_dims':[128]*3,'critic_hidden_dims':[128]*3,'activation':'elu'}
        base=ActorCritic(base_obs,groups,12,**kwargs)
        policy=ParkourActorCritic(obs,groups,12,**kwargs)
        info=policy.initialize_from_wbc(base.state_dict())
        self.assertTrue(info['strict_base_load'])
        torch.testing.assert_close(base.act_inference(base_obs),policy.act_inference(obs),rtol=0,atol=0)
        torch.testing.assert_close(base.evaluate(base_obs),policy.evaluate(obs),rtol=0,atol=0)
        torch.testing.assert_close(base.std,policy.std)
        incomplete=dict(base.state_dict());incomplete.pop(next(iter(incomplete)))
        with self.assertRaises(ValueError):policy.initialize_from_wbc(incomplete)
        optimizer=torch.optim.Adam(policy.parameters(),lr=1.e-3)
        optimizer.zero_grad();policy.act_inference(obs).square().mean().backward();optimizer.step()
        changed={k:v.clone() for k,v in obs.items()};changed['policy'][:,300:]+=1.
        self.assertGreater((policy.act_inference(obs)-policy.act_inference(changed)).abs().max().item(),0.)

    def test_old_climb_checkpoint_contract_rejected(self):
        from climb.contract import validate_climb_checkpoint
        with tempfile.TemporaryDirectory() as td:
            run=Path(td);(run/'params').mkdir();ckpt=run/'model.pt';ckpt.write_bytes(b'not_loaded')
            (run/'params/climb_contract.json').write_text(json.dumps({'schema':'go2-piper-climb20-direct-v1'}))
            with self.assertRaisesRegex(ValueError,'contract mismatch'):
                validate_climb_checkpoint(ckpt,StairSpec().to_dict())

if __name__=='__main__':unittest.main()
