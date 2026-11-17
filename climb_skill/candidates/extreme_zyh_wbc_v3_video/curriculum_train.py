"""Serial training -> stage evaluation/video -> exact optimizer/curriculum resume.

One Isaac process at a time. This supervisor itself imports no simulator.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from climb.video_milestones import write_result
ROOT=Path(__file__).resolve().parent


def run_process(command,log_path):
    print('RUN '+ ' '.join(str(v) for v in command),flush=True)
    with Path(log_path).open('w') as stream:
        process=subprocess.Popen([str(v) for v in command],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        try:code=process.wait()
        except BaseException:
            process.terminate()
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            raise
    if code:raise RuntimeError(f'Process failed ({code}); see {log_path}')


def process_milestones(batch,checkpoint,milestones,device,seed):
    for item in milestones:
        stage=item['stage'];folder=batch/f'stage_{stage}_{round(item["height"]*100):02d}cm'
        folder.mkdir(exist_ok=True)
        for name,episodes,video in [('evaluation',32,False),('video',1,True)]:
            report=folder/(name+'.json')
            if not report.exists():
                command=[sys.executable,'evaluate.py','--checkpoint',checkpoint,'--stage',stage,
                    '--episodes',episodes,'--seed',seed+stage*100+(50 if video else 0),
                    '--report',report,'--headless','--device',device]
                if video:command.append('--video')
                run_process(command,folder/(name+'.log'))
            if not report.is_file():raise RuntimeError(f'Evaluation did not produce {report}')
            result=json.loads(report.read_text())
            if result['checkpoint']!=str(Path(checkpoint).resolve()) or result['stage']!=stage:
                raise RuntimeError('Evaluation report does not match milestone checkpoint/stage')
            if result['missing_terminal']:raise RuntimeError(f'Incomplete rollout: {report}')
        clips=list((folder/'video_video').glob('*.mp4'))
        if not clips or any(p.stat().st_size==0 for p in clips):raise RuntimeError('Video encoder produced no clip')
        summary={'milestone':item,'checkpoint':str(checkpoint),'evaluation':json.loads((folder/'evaluation.json').read_text()),
            'video_result':json.loads((folder/'video.json').read_text()),'videos':[str(p) for p in clips],
            'formal_acceptance':False}
        write_result(folder/'summary.json',summary)
        print(f'STAGE_VIDEO_READY={folder}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--adapt-from',type=Path);src.add_argument('--init-from',type=Path)
    src.add_argument('--resume-job',type=Path,help='Resume this supervisor job, including pending videos')
    p.add_argument('--num-envs',type=int,default=4096)
    p.add_argument('--iterations',type=int,default=20000,help='Total new PPO updates across all recording pauses')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default=os.environ.get('CLIMB_DEVICE','cuda:0'))
    p.add_argument('--output',type=Path,default=ROOT/'outputs')
    args=p.parse_args()
    if args.iterations<1 or args.num_envs<1:p.error('Positive iterations/environments required')
    if args.resume_job:
        batch=args.resume_job.resolve();state=json.loads((batch/'job.json').read_text())
        if state['status']=='complete':print(f'Already complete: {batch}');return
    else:
        batch=args.output.resolve()/datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d_%H-%M-%S_%f_stage_videos')
        batch.mkdir(parents=True,exist_ok=False)
        state={'status':'running','source_flag':'--adapt-from' if args.adapt_from else '--init-from',
            'checkpoint':str((args.adapt_from or args.init_from).resolve()),'iterations':args.iterations,
            'num_envs':args.num_envs,'seed':args.seed,'device':args.device,'next_iteration':0,'segment':0}
        write_result(batch/'job.json',state)
    print(f'CLIMB_VIDEO_JOB={batch}',flush=True)
    while state['next_iteration']<state['iterations'] or state.get('pending'):
        if state.get('pending'):
            process_milestones(batch,state['checkpoint'],state['pending'],state['device'],state['seed']+160000)
            state.pop('pending');write_result(batch/'job.json',state)
            continue
        segment=state['segment'];result_path=batch/f'segment_{segment:03d}.json'
        if not result_path.exists():
            cmd=[sys.executable,'train.py',state['source_flag'],state['checkpoint'],
                '--num-envs',state['num_envs'],'--iterations',state['iterations']-state['next_iteration'],
                '--seed',state['seed'],'--device',state['device'],'--headless',
                '--run-name',f'stage_video_segment_{segment:03d}','--output',batch/'training',
                '--stage-video-result',result_path]
            run_process(cmd,batch/f'segment_{segment:03d}.log')
        if not result_path.exists():raise RuntimeError('Training produced no completion/pause result; inspect segment log before restarting')
        result=json.loads(result_path.read_text())
        if result['status'] not in ('complete','video_pending'):raise RuntimeError('Unexpected training status')
        state.update(checkpoint=result['checkpoint'],source_flag='--resume',next_iteration=result['iteration']+1,
            segment=segment+1,pending=result.get('milestones',[]))
        write_result(batch/'job.json',state)
    state['status']='complete';write_result(batch/'job.json',state)

if __name__=='__main__':main()
