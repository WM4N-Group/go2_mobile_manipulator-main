"""Aggregate reset-before snapshots without altering any simulator/training files."""
from pathlib import Path
from collections import Counter
import json, hashlib, statistics, math

out=Path(__file__).resolve().parent
root=out.parents[1]
d=json.loads((out/'batch.json').read_text())
old=json.loads((root/'reports/climb-progress-15600-20261114-140734/latest-all-stages.json').read_text())
assert len(d['results'])==176
assert not any(r.get('missing_terminal') for r in d['results'])
assert all(r.get('termination_causes') for r in d['results'])
rows=[]
for group in d['groups']:
    selected=[r for r in d['results'] if (not r['stairs'] if group['stage'] is None else r['stairs'] and r['stage']==group['stage'])]
    failed=[r for r in selected if r['failure']]
    flags=Counter(k for r in failed for k,v in r['termination_causes']['flags'].items() if v)
    combinations=Counter(','.join(k for k,v in r['termination_causes']['flags'].items() if v) for r in failed)
    contacts=Counter(c['body'] for r in failed for c in r['termination_causes']['contacts_over_threshold'])
    details={}
    for body in contacts:
        values=[c['max_force_N'] for r in failed for c in r['termination_causes']['contacts_over_threshold'] if c['body']==body]
        details[body]={'episodes':len(values),'force_N_min':min(values),'force_N_median':statistics.median(values),'force_N_max':max(values)}
    assert all(any(r['termination_causes']['flags'].values()) for r in failed)
    rows.append({'group':group['group'],'episodes':len(selected),'successes':sum(r['success'] for r in selected),'failures':len(failed),'timeouts':sum(r['timeout'] for r in selected),'flags':dict(flags),'combinations':dict(combinations),'contact_bodies':details})
fields=['success','failure','timeout','landing_step','strict_completion_step','steps','phase']
replay={k:sum(r[k]==o[k] for r,o in zip(d['results'],old['results'])) for k in fields}
pose_errors=[abs(x-y) for r,o in zip(d['results'],old['results']) for x,y in zip(r['terminal_diagnostics']['root_local'],o['terminal_diagnostics']['root_local'])]
summary={'checkpoint':d['checkpoint'],'checkpoint_sha256':d['checkpoint_sha256'],'groups':rows,'previous_report_comparison':{'matching_records_per_field':replay,'total_records':176,'max_abs_terminal_root_position_difference_m':max(pose_errors)},'note':'Counts overlap if multiple conditions are true in the terminating control step. Sensors identify robot body and resultant force, not the opposing object/contact pair. No relaxed-termination counterfactual was run.'}
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
