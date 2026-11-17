"""Final-stage, resume and PPO-safe checkpoint/record triggers."""
import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
import torch
from climb.video_milestones import qualifying_stages,install_milestone_monitor,StageVideoPause
from curriculum_train import process_milestones
from unittest.mock import patch

class Milestones(unittest.TestCase):
    def test_only_real_third_qualified_episode_and_final_stage(self):
        levels=torch.tensor([0,1,2,3,4,4,1]);good=torch.tensor([2,1,2,2,2,2,2]);yes=torch.ones(7,dtype=torch.bool)
        finished=yes.clone();finished[2]=False
        stairs=yes.clone();stairs[3]=False
        qualified=yes.clone();qualified[5]=False
        self.assertEqual(qualifying_stages(levels,good,qualified,finished,stairs,3),[0,1,4])

    def test_pause_after_update_save_and_resume_deduplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            ids=torch.arange(1);calls=[]
            raw=SimpleNamespace(_robot=SimpleNamespace(_ALL_INDICES=ids),reset_buf=torch.tensor([True]),
                episode_length_buf=torch.tensor([900]),level=torch.tensor([4]),stage_successes=torch.tensor([2]),
                traversal_reached=torch.tensor([True]),success=torch.tensor([False]),failure=torch.tensor([False]),
                is_stair=torch.tensor([True]),curriculum_enabled=True,
                stairs=SimpleNamespace(heights=[.1,.15,.2,.25,.3],steps_by_stage=[1,2,3,4,4]),
                _reset_idx=lambda ids:calls.append('reset'))
            runner=SimpleNamespace(current_learning_iteration=17,logger=SimpleNamespace(log_dir=temp,log=lambda **kw:calls.append('log')),
                save=lambda path:(Path(path).write_bytes(b'checkpoint'),calls.append('save')))
            state=install_milestone_monitor(raw,runner,Path(temp)/'result.json')
            raw._reset_idx(ids);self.assertEqual(calls,['reset']);self.assertFalse((Path(temp)/'result.json').exists())
            with self.assertRaises(StageVideoPause):runner.logger.log(it=17)
            self.assertEqual(calls,['reset','log','save']);self.assertEqual(state['seen'],{4})
            result=json.loads((Path(temp)/'result.json').read_text());self.assertEqual(result['iteration'],17)
            self.assertFalse(result['milestones'][0]['skill_mastered'])
            # A resumed monitor receives persisted seen stages, including top stage.
            raw._reset_idx=lambda ids:None;runner.logger.log=lambda **kw:None
            restored=install_milestone_monitor(raw,runner,Path(temp)/'unused.json',seen=[4])
            raw._reset_idx(ids);runner.logger.log(it=18)
            self.assertEqual(restored['pending'],{})

    def test_worker_runs_batch_then_unselected_video_and_reuses_finished_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            batch=Path(temp);checkpoint=batch/'checkpoint.pt';checkpoint.write_bytes(b'x');calls=[]
            def fake_run(command,log):
                calls.append(command)
                def arg(name):return command[command.index(name)+1]
                report=Path(arg('--report'));report.parent.mkdir(exist_ok=True)
                report.write_text(json.dumps({'checkpoint':str(checkpoint),'stage':0,'missing_terminal':0,'successes':0}))
                if '--video' in command:
                    folder=report.parent/'video_video';folder.mkdir();(folder/'failure.mp4').write_bytes(b'movie')
            milestones=[{'stage':0,'height':.1,'skill_mastered':False}]
            with patch('curriculum_train.run_process',fake_run):
                process_milestones(batch,checkpoint,milestones,'cuda:0',160042)
                process_milestones(batch,checkpoint,milestones,'cuda:0',160042)
            self.assertEqual(len(calls),2)
            self.assertEqual(calls[0][calls[0].index('--episodes')+1],32)
            self.assertEqual(calls[1][calls[1].index('--episodes')+1],1)
            self.assertIn('--video',calls[1])
            summary=json.loads(next(batch.glob('stage*/summary.json')).read_text())
            self.assertEqual(summary['video_result']['successes'],0)

if __name__=='__main__':unittest.main()
