"""Strict warm-start provenance and independently versioned Climb contracts."""
from pathlib import Path
import hashlib
import json
import policy_contract as wbc
from bootstrap import ROOT, REFERENCE, REFERENCE_HASHES, EXPECTED_CONTRACT, REFERENCE_VERSION

SCHEMA='go2-piper-climb-extreme-zyh-wbc-noamp-v3'

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_reference():
    saved=REFERENCE_HASHES
    mismatches=[name for name,digest in saved.items() if not (REFERENCE/name).is_file() or sha256(REFERENCE/name)!=digest]
    if mismatches:
        raise ValueError(f'Frozen reference changed: {mismatches}')
    return len(saved)


def validate_wbc_checkpoint(path):
    checkpoint=Path(path).resolve()
    if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
    manifest_path=checkpoint.parent/'params/policy_contract.json'
    actual=json.loads(manifest_path.read_text())
    expected=EXPECTED_CONTRACT
    mismatches=[k for k,v in expected.items() if actual.get(k)!=v]
    if mismatches: raise ValueError(f'WBC checkpoint contract mismatch: {mismatches}')
    # Also check the snapshot itself against its declared observation/control contract.
    wbc.validate_manifest(manifest_path)
    return {'path':str(checkpoint),'sha256':sha256(checkpoint),
            'source_contract':actual,'reference_version':REFERENCE_VERSION,'reference_path':str(REFERENCE),
            'mode':'walking_weight_initialization_full_finetuning_new_optimizer_new_iteration'}


def manifest(stair_spec,stability_spec=None):
    from .core import StabilitySpec
    stability=StabilitySpec(**(stability_spec or {})).validate().to_dict()
    return json.loads(json.dumps({'schema':SCHEMA,'wbc_contract':wbc.manifest(),
        'arm_target':[0.]*6,'stair_spec':stair_spec,
        'actor_input':531,'critic_input':564,'output':12,
        'network':'climb.policy:WbcTerrainActorCritic',
        'algorithm':'climb.ppo:ExtremeZyhPPO',
        'stability_spec':stability,
        'climb_context':None,'teacher':json.loads((ROOT/'config/method.json').read_text())['wbc_flat_reference'],'actor_base_trainable':True,
        'terrain_encoder':{'sizes':[231,128,64,32],'activation':'CELU',
            'injection':'first_mlp_hidden_preactivation_equivalent_to_concatenation',
            'initialization':'new_projection_zero; all_source_tensors_exactly_copied'},
        'method_spec':json.loads((ROOT/'config/method.json').read_text()),
        'learner_only_labels':{'wbc_flat_mask':1,'actor_input':False,'critic_input':False},
        'amp_enabled':False,'motion_reference_enabled':False,
        'zyh_references_sha256':sha256(ROOT/'upstream/zyh-references.json'),
        'terrain_scan':{'x':[-.5,1.5],'y':[-.5,.5],'resolution':.1,
            'points':231,'ordering':'xy','formula':'clip(root_z-base_height-hit_z,-1,1)',
            'invalid_fill':1.,'source':'simulated_terrain_raycast','history':1},
        'base_observations':{'actor':300,'critic':333,'history':5},
        'rewards':__import__('climb.rewards',fromlist=['WEIGHTS']).WEIGHTS,
        'ascending_reward_factors':__import__('climb.rewards',fromlist=['ASCENDING_FACTORS']).ASCENDING_FACTORS,
        'terminal_rewards':json.loads((ROOT/'config/method.json').read_text())['terminal_rewards'],
        'episode_seconds':45.,
        'source_manifest_sha256':sha256(ROOT/'SHA256.json'),
        'reference_manifest_sha256':hashlib.sha256(json.dumps(REFERENCE_HASHES,sort_keys=True).encode()).hexdigest()}))


def write_run_contract(directory, stair_spec, source, stability_spec=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    (directory/'climb_contract.json').write_text(json.dumps(manifest(stair_spec,stability_spec),indent=2)+'\n')
    (directory/'initialization.json').write_text(json.dumps(source,indent=2)+'\n')
    wbc.write_manifest(directory)
    (directory/'wbc_reference_sha256.json').write_text(json.dumps(REFERENCE_HASHES,indent=2)+'\n')


def validate_climb_checkpoint(path, stair_spec, stability_spec=None):
    path=Path(path).resolve()
    if not path.is_file():raise FileNotFoundError(path)
    actual=json.loads((path.parent/'params/climb_contract.json').read_text())
    if actual!=manifest(stair_spec,stability_spec): raise ValueError('Climb checkpoint task/control/geometry contract mismatch; old versions require their archived source')
    return path
