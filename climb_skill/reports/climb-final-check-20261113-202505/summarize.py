from pathlib import Path
import json,math,statistics,datetime
r=Path(__file__).parent
root=r.parents[1]
seeds=[10001,20001]
data=[json.loads((r/f'stairs-seed{s}.json').read_text()) for s in seeds]
previous=[json.loads((root/f'reports/climb-progress-20261113-144628/seed-{s}.json').read_text()) for s in seeds]
gait=json.loads((r/'gait9999.json').read_text())
prior={n:json.loads((root/f'reports/climb-gait-audit-20261113-150854/{n}.json').read_text()) for n in ['wbc','climb2200','climb2900']}
matched=all(gait['initial_fingerprints']==v['initial_fingerprints'] for v in prior.values())
rows=[]
for stage in range(5):
    g=[row for d in data for row in d['results'] if row['stage']==stage]
    assert len(g)==64 and all(x['stairs'] for x in g)
    row={'height_cm':round(data[0]['stair_spec']['heights'][stage]*100),'steps':data[0]['stair_spec']['steps_by_stage'][stage],
         'successes_by_seed':[d['stages'][stage]['successes'] for d in data],
         'successes':sum(x['success'] for x in g),'episodes':64,
         'previous_2200_successes':sum(d['stages'][stage]['successes'] for d in previous),
         'failures':sum(x['failure'] for x in g),'timeouts':sum(x['timeout'] for x in g),
         'missing_terminal':sum(x.get('missing_terminal',False) for x in g)}
    successful=[x for x in g if x['success']]
    if successful:row['success_terminal_height_above_platform_cm']=statistics.mean(x['root_local'][2]-row['height_cm']/100*row['steps'] for x in successful)*100
    rows.append(row)
comparisons={}
for label,d in {**prior,'climb9999':gait}.items():
    m=d['groups']['flat']['metrics']
    comparisons[label]={'roll_rms_deg':m['roll']['rms']*180/math.pi,'pitch_rms_deg':m['pitch_world']['rms']*180/math.pi,'height_cm':m['root_clearance']['mean']*100,
                        'foot_slip_mps':m['foot_slip_speed']['mean'],'action_delta_rms':m['action_delta_rms']['rms'],'completed_episodes':d['groups']['flat']['episodes'],'failures':d['groups']['flat']['failures'],'timeouts':d['groups']['flat']['timeouts']}
summary={'checkpoint_iteration':9999,'stairs':rows,'flat_gait':comparisons,'gait_initial_fingerprints_match':matched}
(r/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
