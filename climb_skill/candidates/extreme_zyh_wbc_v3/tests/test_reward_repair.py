"""Behavioral regressions for stalling income and exploration/curriculum lock."""
import ast,unittest
from types import SimpleNamespace
import torch
from bootstrap import activate
activate()
from climb.settings import ROOT,METHOD
from climb.rewards import moving_alignment,supported_stop_mask,terminal_terms
from climb.traversal import traversal_state,curriculum_qualification
from climb.core import StairSpec,RECOVER

class RepairTests(unittest.TestCase):
    def test_curriculum_promotes_traversal_without_requiring_static_completion(self):
        from climb.task_rules import curriculum
        qualified=curriculum_qualification(torch.tensor([True,False,True,False]),
            torch.tensor([False,True,False,False]),torch.tensor([False,False,True,False]))
        level=torch.zeros(4,dtype=torch.long);good=level.clone();bad=level.clone()
        for _ in range(3):level,good,bad=curriculum(level,qualified,good,bad,5)
        self.assertEqual(level.tolist(),[1,1,0,0])

    def test_environment_integrates_rates_once_and_terminal_bonus_without_dt(self):
        source=(ROOT/'climb/env.py').read_text();cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef))
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_rewards')
        ns={'torch':torch,'compute_terms':lambda e:{'rate':torch.tensor([3.,3.,3.])},'terminal_terms':terminal_terms}
        exec(__import__('textwrap').dedent(ast.get_source_segment(source,node)),ns)
        env=SimpleNamespace(substep_count=4,cfg=SimpleNamespace(decimation=4),step_dt=.02,
            success=torch.tensor([False,True,False]),failure=torch.tensor([False,False,True]),
            episode_metrics={},num_envs=3,device='cpu')
        actual=ns['_get_rewards'](env)
        torch.testing.assert_close(actual,torch.tensor([.06,20.06,-9.94]))
        torch.testing.assert_close(env.episode_metrics['terminal_success'],torch.tensor([0.,20.,0.]))

    def test_heading_matches_v1_and_rest_or_reverse_earns_nothing(self):
        source=(ROOT/'upstream/zyh_v1/tasks/direct/climb_skill/mdp/geometry.py').read_text()
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='forward_tracking_rewards')
        ns={'torch':torch};exec(ast.get_source_segment(source,node),ns)
        forward=torch.tensor([-.3,0.,.1,.25,.5]);command=torch.ones(5)*.25;heading=torch.linspace(0.,.5,5)
        actual=moving_alignment(torch.exp(-heading.abs()),forward,command)
        torch.testing.assert_close(actual,ns['forward_tracking_rewards'](forward,command,heading)[1],rtol=0,atol=0)
        self.assertEqual(actual[:2].tolist(),[0.,0.])
        self.assertFalse(moving_alignment(torch.ones(5),forward,torch.zeros(5)).any())

    def test_stop_requires_landing_and_current_top_support(self):
        # Zero command alone, phase alone, flight, lower plane: all insufficient.
        result=supported_stop_mask(torch.tensor([0.,0.,0.,0.,0.,.25]),
            torch.tensor([0,RECOVER,RECOVER,RECOVER,RECOVER,RECOVER]),
            torch.tensor([False,False,True,True,True,True]),
            torch.tensor([1.,1.,0.,1.,1.,1.]),
            torch.tensor([[.2]*4,[.2]*4,[.2]*4,[.1]*4,[.2]*4,[.2]*4]),torch.ones(6)*.2)
        self.assertEqual(result.tolist(),[False,False,False,False,True,False])

    def test_v1_terminal_values_and_completion_dominates_unlimited_stop_income(self):
        original=__import__('json').loads((ROOT/'upstream/zyh_v1/config.json').read_text())['task']
        terms=terminal_terms(torch.tensor([False,True,False,True]),torch.tensor([False,False,True,True]))
        self.assertEqual(sum(terms.values()).tolist(),[0.,20.,-10.,-10.])
        self.assertEqual(METHOD['terminal_rewards']['success'],original['success_bonus'])
        self.assertEqual(METHOD['terminal_rewards']['failure'],original['failure_penalty'])
        # Original WBC gamma=.99, 50Hz: maximum positive dense tail is 7.
        # All other running terms are <=0; heading+travel max2, stop max3.5.
        max_rate=max(sum(METHOD['stop_rewards'][k] for k in ('velocity','yaw_rate','height')),
                     METHOD['reward_scales']['tracking_goal_vel']+METHOD['reward_scales']['tracking_yaw'])
        self.assertGreater(METHOD['terminal_rewards']['success'],max_rate*.02/(1.-.99))

    def test_traversal_matches_v1_with_alternating_support_and_rejects_flight(self):
        c=METHOD['curriculum']['traversal'];stairs=StairSpec();n=6
        root=torch.tensor([[2.65,0.,.4]]).repeat(n,1)
        feet=torch.tensor([[[2.85,.15,.12],[2.85,-.15,.12],[2.45,.15,.12],[2.45,-.15,.12]]]).repeat(n,1,1)
        gravity=torch.tensor([[0.,0.,-1.]]).repeat(n,1);yaw=torch.zeros(n);arm=torch.zeros(n)
        yaw[1]=.3;arm[2]=.2;gravity[3,2]=-.5
        failure=torch.zeros(n,dtype=torch.bool);failure[4]=True
        ages=torch.full((n,4),float('inf'));hold=torch.zeros(n);reached=torch.zeros(n,dtype=torch.bool)
        source=(ROOT/'upstream/zyh_v1/tasks/direct/climb_skill/mdp/geometry.py').read_text();ns={'torch':torch}
        for name in ('stable_timer','top_support','update_top_contact_age','platform_ascent_geometry','ascent_confirmation'):
            node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
            exec(ast.get_source_segment(source,node),ns)
        cfg=SimpleNamespace(**c,box_front=2.,box_length=6.,box_width=4.,finish_x=2.5)
        oldages=ages.clone();oldhold=hold.clone();oldreached=reached.clone();height=torch.ones(n)*.1
        for i in range(40):
            forces=torch.zeros(n,4,3);forces[:,[0,3] if i%2 else [1,2],2]=10.;forces[5]=0.
            support=ns['top_support'](feet,forces,height,cfg)
            oldages=ns['update_top_contact_age'](oldages,support,.02)
            geom=ns['platform_ascent_geometry'](feet,oldages,root[:,0],cfg,height)&(yaw.abs()<=c['traversal_heading_tolerance'])
            oldhold,qualified=ns['ascent_confirmation'](oldhold,geom,support,torch.acos(-gravity[:,2]),arm,failure,cfg,.02)
            oldreached|=qualified
            ages,hold,reached=traversal_state(ages,hold,reached,root,feet,forces,gravity,yaw,arm,failure,height,torch.ones(n)*2.,stairs,.02)
            torch.testing.assert_close(ages,oldages);torch.testing.assert_close(hold,oldhold);torch.testing.assert_close(reached,oldreached)
        self.assertEqual(reached.tolist(),[True,False,False,False,False,False])

if __name__=='__main__':unittest.main()
