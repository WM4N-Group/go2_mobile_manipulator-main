"""Explicit V2 weight migration; never silently resume a changed objective."""
import json
from pathlib import Path
import torch
from .contract import manifest,sha256,validate_wbc_checkpoint

# Pinned complete V2 source manifest, not a user-editable schema alone.
PARENT_MANIFEST='4f256ecdefe7cbb75755a7192a406bab04f2bb87cc7ebb5b16feab56628d06a6'


def validate_parent(path,stairs,stability):
    path=Path(path).resolve();params=path.parent/'params'
    old=json.loads((params/'climb_contract.json').read_text());new=manifest(stairs,stability)
    if old['schema']!='go2-piper-climb-extreme-zyh-wbc-noamp-v2' or old['source_manifest_sha256']!=PARENT_MANIFEST:
        raise ValueError('Migration only supports the audited V2 source contract')
    allowed={'schema','teacher','method_spec','terminal_rewards','source_manifest_sha256'}
    mismatch=[k for k in old.keys()|new.keys() if k not in allowed and old.get(k)!=new.get(k)]
    if mismatch:raise ValueError(f'Migration changed observation/control/geometry contract: {mismatch}')
    original=json.loads((params/'initialization.json').read_text())
    source=validate_wbc_checkpoint(original['path'])
    if source['sha256']!=original['sha256']:raise ValueError('Original WBC checkpoint changed')
    state=torch.load(path,map_location='cpu',weights_only=False)
    model=state['model_state_dict'];teacher_hash=bytes(model['wbc_teacher_source_hash'].tolist()).hex()
    if teacher_hash!=source['sha256'] or state['infos']['wbc_teacher_source_sha256']!=teacher_hash:
        raise ValueError('Embedded teacher provenance differs from original WBC')
    wbc=torch.load(source['path'],map_location='cpu',weights_only=False)['model_state_dict']
    for k,v in wbc.items():
        if k.startswith('actor.'):
            torch.testing.assert_close(model['wbc_teacher.'+k[len('actor.'):]],v,rtol=0,atol=0)
    torch.testing.assert_close(model['wbc_teacher_std'],wbc['std'],rtol=0,atol=0)
    return {'mode':'adapt_v2_policy_new_objective','path':str(path),'sha256':sha256(path),
        'source_iteration':int(state['iter']),'parent_manifest_sha256':PARENT_MANIFEST,
        'original_wbc':source,'optimizer_reset':True,'iteration_reset':True,'curriculum_reset':True,
        'actor_critic_std_teacher_preserved':True}
