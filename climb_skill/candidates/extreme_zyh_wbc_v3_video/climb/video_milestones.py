"""Observe actual curriculum promotion thresholds without changing training."""
import json
from pathlib import Path

class StageVideoPause(Exception):
    pass


def qualifying_stages(level, good_streak, qualified, finished, stairs, promote_after):
    eligible=finished & stairs & qualified & (good_streak+1>=promote_after)
    return sorted(set(level[eligible].tolist()))


def write_result(path, result):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(path)


def install_milestone_monitor(raw, runner, result_path, seen=()):
    """Pause only after PPO finishes an update; checkpoint optimizer and curriculum."""
    from .settings import METHOD
    from .traversal import curriculum_qualification
    state={'seen':set(seen),'pending':{}}
    original_reset=raw._reset_idx
    def reset(env_ids):
        ids=raw._robot._ALL_INDICES if env_ids is None else env_ids
        finished=raw.reset_buf[ids] & (raw.episode_length_buf[ids]>0)
        qualified=curriculum_qualification(raw.traversal_reached[ids],raw.success[ids],raw.failure[ids])
        stages=qualifying_stages(raw.level[ids],raw.stage_successes[ids],qualified,finished,
            raw.is_stair[ids],METHOD['curriculum']['promote_after']) if raw.curriculum_enabled else []
        for stage in stages:
            if stage not in state['seen']:
                state['pending'].setdefault(stage,{'stage':stage,'height':raw.stairs.heights[stage],
                    'stairs':raw.stairs.steps_by_stage[stage],
                    'trigger':'first_environment_reaches_three_consecutive_curriculum_qualifications',
                    'skill_mastered':False})
        return original_reset(env_ids)
    raw._reset_idx=reset
    original_log=runner.logger.log
    def log(*args,**kwargs):
        original_log(*args,**kwargs)
        if not state['pending']:return
        stages=sorted(state['pending']);state['seen'].update(stages)
        checkpoint=Path(runner.logger.log_dir)/f'model_{runner.current_learning_iteration}.pt'
        runner.save(str(checkpoint))
        from .contract import sha256
        write_result(result_path,{'status':'video_pending','checkpoint':str(checkpoint.resolve()),
            'checkpoint_sha256':sha256(checkpoint),'iteration':runner.current_learning_iteration,
            'milestones':[state['pending'][s] for s in stages]})
        print(f'CLIMB_STAGE_VIDEO_PAUSE={stages}',flush=True)
        raise StageVideoPause()
    runner.logger.log=log
    return state
